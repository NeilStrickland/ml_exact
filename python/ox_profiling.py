"""Small profiling helpers for OXTrainer, usable from a notebook or script.

Examples, after importing your ox module and constructing the intended model::

    from ox_profiling import benchmark_inference, profile_training

    # Inference timings do not train or modify the network's weights.
    measurements = benchmark_inference(trainer.base_model)

    # This DOES advance training, including replay contents and random state.
    # Use a disposable trainer if that matters for your experiment.
    stats = profile_training(trainer, games=20, epsilon=0.1)
    stats.print_callers("predict")
    # Optional: stats.dump_stats("ox.prof")

For an IPython notebook, the equivalent short profiling command is::

    trainer.train(games=3, epsilon_start=0.1, epsilon_end=0.1, report_every=0)
    %prun -s cumulative -l 30 trainer.train(
        games=20, epsilon_start=0.1, epsilon_end=0.1, report_every=0)

Put the %prun command on one physical line, or use %%prun for a whole cell.
OXTrainer.warmup() fills replay but does not trace inference/gradient graphs;
these helpers prime the actual operations before measuring steady-state work.

Compare on the same backend, hardware, architecture, input dtype, epsilon,
and update budget. Profiled times include profiler overhead; use the separate
inference benchmark or ordinary wall-clock timing for speed comparisons.

References:
https://keras.io/api/models/model_training_apis/
https://docs.python.org/3.13/library/profile.html
https://www.tensorflow.org/guide/function
"""

import cProfile
import pstats
from statistics import median
from time import perf_counter
from timeit import repeat as timeit_repeat

import numpy as np


def benchmark_inference(model, batch_sizes=(1, 128), number=20, repeat=3,
                        warmup_calls=3, include_compiled=True):
    """Compare prediction entry points with the same warmed model and inputs.

    All methods materialize the result as NumPy, including any device-to-host
    synchronization. Uses float32 arrays with shape (batch, 9, 2). On the
    TensorFlow backend, optionally includes a tf.function wrapper created once
    with a variable batch dimension. It uses the model's existing variables;
    it neither copies nor changes weights. No XLA compilation is requested.

    Returns dictionaries containing batch_size, method and ms_per_call.
    Each reported time is the median of `repeat` blocks of `number` calls.
    """
    import keras

    if number < 1 or repeat < 1 or warmup_calls < 1:
        raise ValueError("number, repeat and warmup_calls must be positive")

    backend = keras.backend.backend()
    compiled = None
    if include_compiled and backend == "tensorflow":
        import tensorflow as tf

        @tf.function(input_signature=[tf.TensorSpec([None, 9, 2], tf.float32)])
        def compiled(states):
            return model(states, training=False)

        print(f"Keras {keras.__version__}; TensorFlow {tf.__version__}")
    else:
        print(f"Keras {keras.__version__}; backend={backend}")

    print(f"{'batch':>6}  {'method':<24} {'ms/call':>12}")
    measurements = []
    for batch in batch_sizes:
        if batch < 1:
            raise ValueError("batch sizes must be positive")
        x = np.zeros((batch, 9, 2), dtype=np.float32)
        methods = {
            "predict": lambda: model.predict(x, verbose=0),
            "predict_on_batch": lambda: model.predict_on_batch(x),
            "direct": lambda: keras.ops.convert_to_numpy(model(x, training=False)),
        }
        if compiled is not None:
            methods["tf.function"] = lambda: compiled(x).numpy()

        reference = methods["predict"]()
        for name, call in methods.items():
            for _ in range(warmup_calls):
                result = call()
            np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-6)
            seconds = timeit_repeat(call, number=number, repeat=repeat)
            ms = 1000 * median(seconds) / number
            row = dict(batch_size=int(batch), method=name, ms_per_call=float(ms))
            measurements.append(row)
            print(f"{batch:6d}  {name:<24} {ms:12.4f}", flush=True)
    return measurements


def profile_training(trainer, games=20, epsilon=0.1, prime_games=3,
                     updates_per_game=2, limit=30):
    """Print cumulative cProfile timings for a short OXTrainer training run.

    Primes real training before starting the profiler. Fixed epsilon avoids
    conflating changes in exploration with changes in execution speed.
    This function mutates the supplied trainer, its optimizer/replay buffer,
    and the random generator used by its train() method.

    Returns a pstats.Stats instance, supporting print_callers(), print_callees()
    and dump_stats(). Cumulative times overlap: do not sum nested rows.
    """
    if games < 1 or prime_games < 0 or updates_per_game < 1:
        raise ValueError("invalid training/profile budget")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must lie in [0, 1]")

    kwargs = dict(epsilon_start=epsilon, epsilon_end=epsilon,
                  updates_per_game=updates_per_game, report_every=0)
    if prime_games:
        trainer.train(games=prime_games, **kwargs)

    profiler = cProfile.Profile()
    start = perf_counter()
    profiler.enable()
    try:
        trainer.train(games=games, **kwargs)
    finally:
        profiler.disable()
    elapsed = perf_counter() - start
    print(f"Profiled {games} games in {elapsed:.3f}s (includes profiler overhead).")
    stats = pstats.Stats(profiler).strip_dirs().sort_stats("cumulative")
    stats.print_stats(limit)
    return stats
