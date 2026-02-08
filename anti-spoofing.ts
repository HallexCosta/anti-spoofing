// Polyfill deprecated/removed util functions for Node 22+, required by tfjs-node
import util from 'util';
if (typeof (util as any).isNullOrUndefined !== 'function') {
  (util as any).isNullOrUndefined = (val: unknown) => val === null || val === undefined;
}
if (typeof (util as any).isArray !== 'function') {
  (util as any).isArray = Array.isArray;
}

import fs from 'fs';
import process from 'process';
import * as log from '@vladmandic/pilogger';
import * as tf from '@tensorflow/tfjs-node';

interface ModelOptions {
  modelPath: string;
  outputTensors: string[];
}

interface ImageResult {
  fileName: string;
  tensor: tf.Tensor4D;
  inputShape: [number, number];
  outputShape: number[];
  size: number;
}

const modelOptions: ModelOptions = {
  modelPath: 'file://model/anti-spoofing.json',
  outputTensors: ['activation_4'],
};

// load image from file and prepares image tensor that fits the model
async function loadImage(fileName: string, inputSize: number): Promise<ImageResult> {
  const data = fs.readFileSync(fileName);
  let inputShape: [number, number] = [0, 0];
  let size = 0;
  const tensor = tf.tidy(() => {
    const buffer = tf.node.decodeImage(data) as tf.Tensor3D;
    inputShape = [buffer.shape[1], buffer.shape[0]];
    size = buffer.size;
    const resize = tf.image.resizeBilinear(buffer, [inputSize, inputSize]);
    const normalize = tf.div(resize, 255);
    return tf.expandDims(normalize, 0) as tf.Tensor4D;
  });
  return {
    fileName,
    tensor,
    inputShape,
    outputShape: tensor.shape as number[],
    size,
  };
}

async function main(): Promise<void> {
  log.header();

  // init tensorflow
  await tf.enableProdMode();
  await tf.setBackend('tensorflow');
  await tf.ready();

  // load model
  const model = await tf.loadGraphModel(modelOptions.modelPath);
  log.info('Loaded model', modelOptions, 'tensors:', tf.engine().memory().numTensors, 'bytes:', tf.engine().memory().numBytes);

  // load image and get appropriate tensor for it
  const inputSize = (Object.values((model as any).modelSignature['inputs'])[0] as any).tensorShape.dim[2].size;
  const imageFile = process.argv.length > 2 ? process.argv[2] : null;
  if (!imageFile || !fs.existsSync(imageFile)) {
    log.error('Specify a valid image file');
    process.exit();
  }
  const img = await loadImage(imageFile, inputSize);
  log.info('Loaded image:', img.fileName, 'inputShape:', img.inputShape, 'outputShape:', img.outputShape);

  // run actual prediction
  const res = model.execute(img.tensor, modelOptions.outputTensors) as tf.Tensor;
  const real = await res.data();
  log.data('Real?', real[0]);
}

main();
