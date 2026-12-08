import trainedWeights from "./digits-weights.js";

export const N = 6;
const DIGITS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

function validateDigit(value) {
    if (!Number.isInteger(value) || value < 0 || value > 9) {
        throw new RangeError("value must be a digit from 0 to 9");
    }
}

// Each parameter has an inclusive range based on the preceding parameters.
// The same ranges define valid shapes and enumerate them in dataset order.
function parameterRanges(value, [a, b, c, d, e, f]) {
    const last = N - 1;
    const wide = [[0, last - 2], [a + 2, last]];
    const tall = (top, middle) => [[0, last - 4], [top + 2, last - 2], [middle + 2, last]];

    switch (value) {
        case 0: return [...wide, [0, last - 2], [c + 2, last]];
        case 1: return [[0, last], [0, last - 1], [b + 1, last]];
        case 2: return [[0, last - 1], [a + 1, last], [a + 1, last], [0, c - 1], ...tall(e, f)];
        case 3: return [[0, last - 1], [a + 1, last], [0, b - 1], [0, b - 1], ...tall(e, f)];
        case 4: return [...wide, [0, last - 2], [c + 1, last - 1], [0, d - 1], [d + 1, last]];
        case 5: return [[0, last - 1], [a + 1, last], [0, b - 1], [c + 1, last], ...tall(e, f)];
        case 6:
        case 8:
        case 9: return [...wide, ...tall(c, d)];
        case 7: return [[0, last - 1], [a + 1, last], [0, last - 1], [c + 1, last]];
    }
}

export class Digit {
    constructor(value, params) {
        validateDigit(value);
        this.value = value;
        this.params = Array.from(params);
        const ranges = parameterRanges(value, this.params);
        if (this.params.length !== ranges.length) {
            throw new RangeError("wrong number of shape parameters");
        }
        if (ranges.some(([min, max], i) => {
            const param = this.params[i];
            return !Number.isInteger(param) || param < min || param > max;
        })) {
            throw new RangeError("bad dimensions");
        }

        this.image = Array.from({ length: N }, () => Array(N).fill(0));
        const [a, b, c, d, e, f, g] = this.params;
        switch (value) {
            case 0:
                this.hl(a, b, c);
                this.hl(a, b, d);
                this.vl(a, c, d);
                this.vl(b, c, d);
                break;
            case 1:
                this.vl(a, b, c);
                break;
            case 2:
                this.hl(d, c, e);
                this.hl(a, c, f);
                this.hl(a, b, g);
                this.vl(c, e, f);
                this.vl(a, f, g);
                break;
            case 3:
                this.hl(a, b, e);
                this.hl(c, b, f);
                this.hl(d, b, g);
                this.vl(b, e, g);
                break;
            case 4:
                this.hl(a, b, d);
                this.vl(a, c, d);
                this.vl(b, e, f);
                break;
            case 5:
                this.hl(a, b, g);
                this.hl(c, b, f);
                this.hl(c, d, e);
                this.vl(c, e, f);
                this.vl(b, f, g);
                break;
            case 6:
                this.hl(a, b, e);
                this.hl(a, b, d);
                this.vl(a, c, e);
                this.vl(b, d, e);
                break;
            case 7:
                this.hl(a, b, c);
                this.vl(b, c, d);
                break;
            case 8:
                this.hl(a, b, c);
                this.hl(a, b, d);
                this.hl(a, b, e);
                this.vl(a, c, e);
                this.vl(b, c, e);
                break;
            case 9:
                this.hl(a, b, d);
                this.hl(a, b, c);
                this.vl(a, c, d);
                this.vl(b, c, e);
                break;
        }
    }

    hl(left, right, row) {
        for (let col = left; col <= right; col++) {
            this.image[row][col] = 1;
        }
    }

    vl(col, top, bottom) {
        for (let row = top; row <= bottom; row++) {
            this.image[row][col] = 1;
        }
    }

    oneHot() {
        return DIGITS.map(value => Number(value === this.value));
    }

    static listAllParams(value = null) {
        if (value === null) return DIGITS.map(digit => Digit.listAllParams(digit));
        validateDigit(value);

        const results = [];
        function append(params) {
            const range = parameterRanges(value, params)[params.length];
            if (!range) {
                results.push(params);
                return;
            }
            const [min, max] = range;
            for (let param = min; param <= max; param++) {
                append([...params, param]);
            }
        }
        append([]);
        return results;
    }

    static listAll(value = null) {
        if (value === null) return DIGITS.map(digit => Digit.listAll(digit));
        return Digit.listAllParams(value).map(params => new Digit(value, params));
    }

    static random(value = Math.floor(Math.random() * 10)) {
        if (value === null) return Digit.random();
        const params = Digit.listAllParams(value);
        return new Digit(value, params[Math.floor(Math.random() * params.length)]);
    }

    static xyDataset() {
        const digits = Digit.listAll().flat();
        return [digits.map(digit => digit.image), digits.map(digit => digit.oneHot())];
    }
}

function weightedSums(input, layer) {
    return layer.weights.map((weights, unit) => {
        let sum = layer.bias[unit];
        for (let i = 0; i < weights.length; i++) {
            sum += input[i] * weights[i];
        }
        return sum;
    });
}

const relu = value => Math.max(0, value);

function softmax(scores) {
    const max = Math.max(...scores);
    const terms = scores.map(score => Math.exp(score - max));
    const total = terms.reduce((sum, term) => sum + term, 0);
    return terms.map(term => term / total);
}

function argmax(values) {
    return values.indexOf(Math.max(...values));
}

class DigitModel {
    constructor(weights, activateOutput) {
        this.weights = weights;
        this.activateOutput = activateOutput;
    }

    /** Return the first convolution's ReLU activations as [row][column][channel]. */
    extractFeatures(image) {
        const layer = this.weights.features;
        return image.map((rowPixels, row) => rowPixels.map((_, col) =>
            layer.weights.map((kernel, channel) => {
                let sum = layer.bias[channel];
                // Keras Conv2D uses cross-correlation with zero padding.
                for (let y = 0; y < 3; y++) {
                    for (let x = 0; x < 3; x++) {
                        sum += kernel[y][x] * (image[row + y - 1]?.[col + x - 1] ?? 0);
                    }
                }
                return relu(sum);
            })
        ));
    }

    /** Return the second convolution's ReLU activations as a vector. */
    extractEmbedding(image) {
        return this.embeddingFromFeatures(this.extractFeatures(image));
    }

    embeddingFromFeatures(features) {
        return weightedSums(features.flat(2), this.weights.counts).map(relu);
    }

    /** Return every layer's activations for a single 6×6 image. */
    inspect(image) {
        const features = this.extractFeatures(image);
        const embedding = this.embeddingFromFeatures(features);
        const output = this.activateOutput(weightedSums(embedding, this.weights.output));
        return { features, embedding, output };
    }

    /** Return a 10-element output vector for each image in the batch. */
    predict(images) {
        return images.map(image => this.inspect(image).output);
    }

    classify(image) {
        return argmax(this.inspect(image).output);
    }
}

export class ExactModel extends DigitModel {
    constructor() {
        const featureSpecs = [
            [[0, -1, 0], [1, 1, 1], [0, -1, 0], -2, "HM", "horizontal middle", "red"],
            [[0, -1, 0], [-1, 1, 1], [0, -1, 0], -1, "HL", "horizontal left end", "red"],
            [[0, -1, 0], [1, 1, -1], [0, -1, 0], -1, "HR", "horizontal right end", "red"],
            [[0, 1, 0], [-1, 1, -1], [0, 1, 0], -2, "VM", "vertical middle", "blue"],
            [[0, -1, 0], [-1, 1, -1], [0, 1, 0], -1, "VT", "vertical top end", "blue"],
            [[0, 1, 0], [-1, 1, -1], [0, -1, 0], -1, "VB", "vertical bottom end", "blue"],
            [[-1, -1, 0], [-1, 1, 1], [0, 1, -1], -2, "TL", "top left corner", "green"],
            [[0, -1, -1], [1, 1, -1], [-1, 1, 0], -2, "TR", "top right corner", "green"],
            [[0, 1, -1], [-1, 1, 1], [-1, -1, 0], -2, "BL", "bottom left corner", "green"],
            [[-1, 1, 0], [1, 1, -1], [0, -1, -1], -2, "BR", "bottom right corner", "green"],
            [[-1, 1, -1], [-1, 1, 1], [-1, 1, -1], -3, "RT", "right tee", "purple"],
            [[-1, 1, -1], [1, 1, -1], [-1, 1, -1], -3, "LT", "left tee", "purple"],
        ];
        const features = {
            weights: featureSpecs.map(spec => spec.slice(0, 3)),
            bias: featureSpecs.map(spec => spec[3]),
        };

        // Count the two horizontal ends, two vertical ends, four corners, and two tees.
        const channels = features.weights.length;
        const countWeights = Array.from({ length: 12 }, () => Array(N * N * channels).fill(0));
        const countedChannels = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11];
        for (let row = 0; row < N; row++) {
            for (let col = 0; col < N; col++) {
                const offset = (row * N + col) * channels;
                countedChannels.forEach((channel, count) => {
                    countWeights[count][offset + channel] = 1;
                });
                // A signed sum of corner row positions distinguishes 2 from 5.
                for (const count of [10, 11]) {
                    countWeights[count][offset + 6] = row;
                    countWeights[count][offset + 7] = -row;
                    countWeights[count][offset + 8] = row;
                    countWeights[count][offset + 9] = -row;
                }
            }
        }
        const counts = {
            weights: countWeights,
            bias: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1],
        };
        const output = {
            weights: [
                [-1, -1, -1, -1,  1,  1,  1,  1, -1, -1,  0,  0],
                [-1, -1,  1,  1, -1, -1, -1, -1, -1, -1,  0,  0],
                [ 1,  1, -1, -1,  1,  1,  1,  1, -1, -1,  1, -1],
                [ 1, -1, -1, -1, -1,  1, -1,  1, -1,  1,  0,  0],
                [-1, -1,  1,  1, -1, -1,  1, -1, -1,  1,  0,  0],
                [ 1,  1, -1, -1,  1,  1,  1,  1, -1, -1, -1,  1],
                [-1, -1,  1, -1, -1,  1,  1,  1,  1, -1,  0,  0],
                [ 1, -1, -1,  1, -1,  1, -1, -1, -1, -1,  0,  0],
                [-1, -1, -1, -1,  1,  1,  1,  1,  1,  1,  0,  0],
                [-1, -1, -1,  1,  1,  1,  1, -1, -1,  1,  0,  0],
            ],
            bias: [-3, -1, -6, -5, -4, -5, -4, -2, -5, -4],
        };
        super({ features, counts, output }, scores => scores.map(relu));
        this.featureCodes = featureSpecs.map(spec => spec[4]);
        this.featureNames = featureSpecs.map(spec => spec[5]);
        this.featureColors = featureSpecs.map(spec => spec[6]);
    }

    check() {
        const [images, labels] = Digit.xyDataset();
        return this.predict(images).every((output, i) =>
            output.every((score, digit) => score === labels[i][digit])
        );
    }

    showFeatures(canvas, image) {
        const positions = [
            [0, 1], [0, 0], [0, 2], [1, 3], [0, 3], [2, 3],
            [3, 0], [3, 1], [3, 2], [3, 3], [1, 0], [2, 0],
        ];
        const features = this.extractFeatures(image);
        drawOnCanvas(canvas, ctx => {
            const panel = grid(canvas, 4, 4);
            drawHeatmap(ctx, image, panel(1, 1, 2, 2));
            positions.forEach(([row, col], channel) => {
                drawHeatmap(ctx, featureChannel(features, channel), panel(row, col), this.featureColors[channel]);
            });
        });
    }
}

export class ApproxModel extends DigitModel {
    /** Weights use the output-channel-first layout in digits-weights.js. */
    constructor(weights = trainedWeights) {
        super(weights, softmax);
        this.p = weights.features.weights.length;
        this.q = weights.counts.weights.length;
    }

    check() {
        const [images, labels] = Digit.xyDataset();
        const outputs = this.predict(images);
        const correct = outputs.filter((output, i) => argmax(output) === argmax(labels[i]));
        return correct.length / outputs.length;
    }

    showKernels(canvas) {
        const colors = ["red", "green", "blue"];
        drawOnCanvas(canvas, ctx => {
            const panel = grid(canvas, 1, this.p);
            this.weights.features.weights.forEach((kernel, channel) => {
                const values = kernel.flat();
                const color = this.p === 3 ? colors[channel] : "gray";
                drawHeatmap(ctx, kernel, panel(0, channel), color, Math.min(...values), Math.max(...values));
            });
        });
    }

    showFeatures(canvas, image) {
        const featurePanels = this.p === 3 || this.p === 4 ? 1 : this.p;
        drawOnCanvas(canvas, ctx => {
            const panel = grid(canvas, 1, 1 + featurePanels);
            drawHeatmap(ctx, image, panel(0, 0));
            drawApproxFeatures(ctx, this.extractFeatures(image), panel(0, 1, featurePanels));
        });
    }

    showFeaturesChart(canvas) {
        drawOnCanvas(canvas, ctx => {
            const panel = grid(canvas, 10, 10);
            for (const digit of DIGITS) {
                for (let sample = 0; sample < 5; sample++) {
                    const { image } = Digit.random(digit);
                    drawHeatmap(ctx, image, panel(digit, 2 * sample));
                    drawApproxFeatures(ctx, this.extractFeatures(image), panel(digit, 2 * sample + 1));
                }
            }
        });
    }

    showEmbedding(canvas) {
        const groups = Digit.listAll().map(digits =>
            digits.map(digit => this.extractEmbedding(digit.image))
        );
        drawOnCanvas(canvas, ctx => drawEmbedding(ctx, canvas, groups));
    }
}

function drawOnCanvas(canvas, draw) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("A 2D canvas context is required");
    ctx.save();
    try {
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        draw(ctx);
    } finally {
        ctx.restore();
    }
}

function grid(canvas, rows, columns) {
    const cell = Math.min(canvas.width / columns, canvas.height / rows);
    const gap = cell * 0.04;
    const left = (canvas.width - cell * columns) / 2;
    const top = (canvas.height - cell * rows) / 2;
    return (row, col, colSpan = 1, rowSpan = 1) => ({
        x: left + col * cell + gap / 2,
        y: top + row * cell + gap / 2,
        width: cell * colSpan - gap,
        height: cell * rowSpan - gap,
    });
}

function drawPixels(ctx, pixels, box, color) {
    const size = Math.min(box.width / pixels[0].length, box.height / pixels.length);
    const left = box.x + (box.width - size * pixels[0].length) / 2;
    const top = box.y + (box.height - size * pixels.length) / 2;
    pixels.forEach((row, y) => row.forEach((pixel, x) => {
        // Rounded edges keep adjacent cells flush at fractional canvas sizes.
        const x0 = Math.round(left + x * size);
        const y0 = Math.round(top + y * size);
        ctx.fillStyle = color(pixel);
        ctx.fillRect(x0, y0, Math.round(left + (x + 1) * size) - x0, Math.round(top + (y + 1) * size) - y0);
    }));
}

const HEAT_COLORS = {
    gray: [0, 0, 0],
    red: [165, 15, 21],
    green: [0, 109, 44],
    blue: [8, 81, 156],
    purple: [106, 51, 127],
};

function drawHeatmap(ctx, pixels, box, color = "gray", min = 0, max = 1) {
    drawPixels(ctx, pixels, box, value => {
        const t = max === min ? 0 : Math.max(0, Math.min(1, (value - min) / (max - min)));
        const rgb = HEAT_COLORS[color].map(component => Math.round(255 + t * (component - 255)));
        return `rgb(${rgb.join(",")})`;
    });
}

function featureChannel(features, channel) {
    return features.map(row => row.map(pixel => pixel[channel]));
}

function drawApproxFeatures(ctx, features, box) {
    const channels = features[0][0].length;
    // Apply the same sigmoid as the Python feature plots for display.
    const display = features.map(row => row.map(pixel => pixel.map(value => 1 / (1 + Math.exp(-value)))));
    if (channels === 3 || channels === 4) {
        drawPixels(ctx, display, box, ([r, g, b, a = 1]) =>
            `rgba(${Math.floor(r * 255)},${Math.floor(g * 255)},${Math.floor(b * 255)},${a})`
        );
        return;
    }
    const width = box.width / channels;
    for (let channel = 0; channel < channels; channel++) {
        drawHeatmap(ctx, featureChannel(display, channel), {
            ...box, x: box.x + channel * width, width: width * 0.96,
        });
    }
}

function drawEmbedding(ctx, canvas, groups) {
    const colors = ["blue", "darkorange", "green", "red", "purple", "brown", "deeppink", "gray", "olive", "darkcyan"];
    const maxima = [0, 0, 0];
    for (const group of groups) {
        for (const point of group) {
            for (let axis = 0; axis < 3; axis++) {
                maxima[axis] = Math.max(maxima[axis], point[axis] ?? 0);
            }
        }
    }

    // Project the first three embedding coordinates onto the canvas.
    const scale = Math.min(canvas.width / 2.5, canvas.height / 2);
    const originX = canvas.width / 2;
    const originY = canvas.height * 0.72;
    function project(point) {
        const [x, y, z] = maxima.map((max, axis) => (point[axis] ?? 0) / (max || 1));
        return [originX + scale * (x - y) * 0.85, originY + scale * (0.28 * (x + y) - z)];
    }

    ctx.strokeStyle = "#555";
    ctx.fillStyle = "#222";
    ctx.lineWidth = 1;
    ctx.font = `${Math.max(1, Math.min(13, canvas.width / 45, canvas.height / 20))}px sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    for (let axis = 0; axis < 3; axis++) {
        const end = [0, 0, 0];
        end[axis] = maxima[axis] || 1;
        const [x, y] = project(end);
        ctx.beginPath();
        ctx.moveTo(originX, originY);
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.fillText(`Feature ${axis + 1}`, x, y - 4);
    }

    groups.forEach((group, digit) => {
        ctx.fillStyle = colors[digit];
        for (const point of group) {
            const [x, y] = project(point);
            ctx.beginPath();
            ctx.arc(x, y, Math.min(2, scale / 80), 0, 2 * Math.PI);
            ctx.fill();
        }
        ctx.fillText(String(digit), canvas.width * (digit + 0.5) / 10, canvas.height * 0.98);
    });
}
