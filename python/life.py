import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np
import keras
from keras import layers, initializers
from plotly.subplots import make_subplots
from plotly import graph_objects as go
from IPython.display import display
import ipywidgets as widgets

# Here we build a handcrafted model that computes the
# recurrence rule for Conway's Game of Life.  We rely on 
# following formulation of the rule: if the value at a 
# cell is u in {0,1}, and the sum of the values at the
# 8 adjacent cells is v, then the new value of u is 1
# if u + 2v lies in {5,6,7}, and 0 otherwise.  We also use
# the fact that (x-4)_+ - (x-5)_+ - (x-7)_+ + (x-8)_+
# is 1 for x in {5,6,7} and 0 for other integer x.


class LifeModel(keras.Model):
    """
    A model for the game of life.
    """

    def __init__(self, height, width):
        self.height = height
        self.width = width
        m1 =     np.ones((1, 4), dtype=np.float32)
        m2 = 2 * np.ones((1, 4), dtype=np.float32)
        m3 = np.array([[m2, m2, m2], [m2, m1, m2], [m2, m2, m2]])
        b  = np.array([-4, -5, -7, -8])
        m4 = np.array([[1], [-1], [-1], [1]])
        inp = keras.Input(shape=(height, width), dtype=np.float32)
        reshape0 = layers.Reshape((height, width, 1))(inp)
        conv = layers.Conv2D(
            filters=4, 
            kernel_size=[3, 3], 
            strides=[1, 1], 
            padding='same', 
            input_shape=(height, width, 1), 
            activation='relu',
            kernel_initializer=initializers.Constant(m3), # type: ignore
            bias_initializer=initializers.Constant(b), # type: ignore
            trainable=False
        )(reshape0)
        dense = layers.Dense(
            units=1, 
            kernel_initializer=initializers.Constant(m4), # type: ignore
            bias_initializer=initializers.Constant([0]), # type: ignore
            trainable=False
        )(conv)

        out = layers.Reshape((height, width))(dense)
        super().__init__(inputs=inp, outputs=out)

class LifeBoard:
    """
    A board for the game of life.
    """

    basic = {
        "block"  : np.ones((2,2)),
        "beehive": np.array([[0,1,1,0],[1,0,0,1],[0,1,1,0]]),
        "loaf"   : np.array([[0,1,1,0],[1,0,0,1],[0,1,0,1],[0,0,1,0]]),
        "boat"   : np.array([[1,1,0],[1,0,1],[0,1,0]]),
        "tub"    : np.array([[0,1,0],[1,0,1],[0,1,0]]),
        "blinker": np.array([[1,1,1]]),
        "toad"   : np.array([[0,1,1,1],[1,1,1,0]]),
        "beacon" : np.array([[1,1,0,0],[1,1,0,0],[0,0,1,1],[0,0,1,1]]),
        "pulsar" : np.array([
                    [0,0,1,1,1,0,0,0,1,1,1,0,0],
                    [0,0,0,0,0,0,0,0,0,0,0,0,0],
                    [1,0,0,0,0,1,0,1,0,0,0,0,1],
                    [1,0,0,0,0,1,0,1,0,0,0,0,1],
                    [1,0,0,0,0,1,0,1,0,0,0,0,1],
                    [0,0,1,1,1,0,0,0,1,1,1,0,0],
                    [0,0,0,0,0,0,0,0,0,0,0,0,0],
                    [0,0,1,1,1,0,0,0,1,1,1,0,0],
                    [1,0,0,0,0,1,0,1,0,0,0,0,1],
                    [1,0,0,0,0,1,0,1,0,0,0,0,1],
                    [1,0,0,0,0,1,0,1,0,0,0,0,1],
                    [0,0,0,0,0,0,0,0,0,0,0,0,0],
                    [0,0,1,1,1,0,0,0,1,1,1,0,0]]),
        "glider" : np.array([[0,1,0],[0,0,1],[1,1,1]]),
        "lwss"   : np.array([
                    [0,1,0,0,1],
                    [1,0,0,0,0],
                    [1,0,0,0,1],
                    [1,1,1,1,0]]),
        "mwss": np.array([
                    [0,0,0,1,0,0],
                    [0,1,0,0,0,1],
                    [1,0,0,0,0,0],
                    [1,0,0,0,0,1],
                    [1,1,1,1,1,0]]),
        "hwss": np.array([
                    [0,0,0,1,1,0,0],
                    [0,1,0,0,0,0,1],
                    [1,0,0,0,0,0,0],
                    [1,0,0,0,0,0,1],
                    [1,1,1,1,1,1,0]]),
        "gosper_gun" : np.array([
                    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,1],
                    [0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,1],
                    [1,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                    [1,1,0,0,0,0,0,0,0,0,1,0,0,0,1,0,1,1,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                    [0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]]),
    }

    def __init__(self, height=1, width=1, cells=None):
        if cells is None:
            self.height = height
            self.width = width
            self.cells = np.zeros((height, width), dtype=np.int32) # type: ignore
        else:
            self.cells = np.array(cells, dtype=np.int32)
            self.height, self.width = self.cells.shape
        self.stepper = LifeModel(self.height, self.width)

    def add(self, pattern, x0=0, y0=0, twist=0):
        """
        Add a pattern to the board.
        """
        if isinstance(pattern, str):
            pattern = LifeBoard.basic[pattern]
        p = LifeBoard.twist(twist, pattern)
        assert p is not None
        h, w = p.shape
        self.cells[y0:y0+h, x0:x0+w] = p

    def step(self):
        x = np.array([self.cells], dtype=np.float32)
        y = self.stepper(x).numpy().astype(np.int32)[0]
        self.cells = y
        
    def show(self, fig=None):
        if fig is None:
            d = np.round(500 / max(self.width, self.height))
            fig = go.Figure()
            fig.update_layout(
                width=self.width * d, 
                height=self.height * d, 
                margin=dict(l=2,r=2,b=2,t=2)
            )

            fig.update_xaxes(range=[0,self.width ], 
                             showticklabels=False, 
                             showgrid=True, 
                             zeroline=False)
            fig.update_yaxes(range=[0,self.height], 
                             showticklabels=False, 
                             showgrid=True, 
                             zeroline=False, 
                             autorange="reversed",
                             scaleanchor="x",
                             scaleratio=1)
        xs = np.arange(self.width + 1)
        ys = np.arange(self.height + 1)
        fig.add_trace(
            go.Heatmap(
                x=xs,
                y=ys,
                z=self.cells,
                colorscale='Greys',
                showscale=False
            )
        )
        return fig

    def show_movie(self):
        xs = np.arange(self.width + 1)
        ys = np.arange(self.height + 1)
        fig = go.FigureWidget(
            data=[go.Heatmap(
                z=self.cells, 
                x=xs, y=ys, zmin=0, zmax=1, 
                colorscale="Greys",
                showscale=False)]
        )
        d = np.round(500 / max(self.width, self.height))
        fig.update_layout(
            width=self.width * d, 
            height=self.height * d, 
            margin=dict(l=2,r=2,b=2,t=2)
        )

        fig.update_xaxes(range=[0,self.width ], 
                            showticklabels=False, 
                            showgrid=True, 
                            zeroline=False)
        fig.update_yaxes(range=[0,self.height], 
                            showticklabels=False, 
                            showgrid=True, 
                            zeroline=False, 
                            autorange="reversed",
                            scaleanchor="x",
                            scaleratio=1)

        play = widgets.Play(
            value=0, min=0, max=10_000, step=1, interval=100, description="Play"
        )
        slider = widgets.IntSlider(value=0, min=0, max=10000, description="Step")
        widgets.jslink((play, "value"), (slider, "value"))

        def on_step_change(change):
            with fig.batch_update():
                self.step()
                fig.data[0].z = self.cells

        slider.observe(on_step_change, names="value")

        display(widgets.VBox([widgets.HBox([play, slider]), fig]))

    @staticmethod
    def twist(i, a):
        if i == 0:
            return a
        elif i == 1:
            return a[:,::-1].T
        elif i == 2:
            return a[::-1,::-1]
        elif i == 3:
            return a.T[:,::-1]
        elif i == 4:
            return a[::-1,:]
        elif i == 5:
            return a[::-1,::-1].T
        elif i == 6:
            return a.T
        elif i == 7:
            return a[:,::-1]


