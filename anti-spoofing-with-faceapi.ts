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
import path from 'path';
import * as log from '@vladmandic/pilogger';
import * as tf from '@tensorflow/tfjs-node';
import * as faceapi from '@vladmandic/face-api';

const modelPathRoot = 'node_modules/@vladmandic/face-api/model';
const minConfidence = 0.5;
const fakeThreshold = 0.8;
const maxResults = 5;
let optionsSSDMobileNet: faceapi.SsdMobilenetv1Options;

async function main(): Promise<void> {
  log.header();
  log.info('FaceAPI with AntiSpoofing');

  const input = process.argv[2];
  if (!input || !fs.existsSync(input)) {
    log.error('input image file missing');
    process.exit(1);
  }

  log.info('Initializing TFJS');
  await (faceapi.tf as any).setBackend('tensorflow');
  await (faceapi.tf as any).ready();

  log.info('Loading FaceAPI models');
  const modelPath = path.join(__dirname, '..', modelPathRoot);
  await faceapi.nets.ssdMobilenetv1.loadFromDisk(modelPath);
  await faceapi.nets.ageGenderNet.loadFromDisk(modelPath);
  await faceapi.nets.faceLandmark68Net.loadFromDisk(modelPath);
  await faceapi.nets.faceRecognitionNet.loadFromDisk(modelPath);
  await faceapi.nets.faceExpressionNet.loadFromDisk(modelPath);
  optionsSSDMobileNet = new faceapi.SsdMobilenetv1Options({ minConfidence, maxResults });

  log.info('Loading Anti-Spoofing model');
  const antispoofing = await tf.loadGraphModel('file://model/anti-spoofing.json');
  const inputSize = (Object.values((antispoofing as any).modelSignature['inputs'])[0] as any).tensorShape.dim[2].size;

  const buffer = fs.readFileSync(input);
  const decode = tf.node.decodeImage(buffer, 3) as tf.Tensor3D;
  const tensor = tf.expandDims(decode, 0) as tf.Tensor4D;
  tf.dispose(decode);
  log.info('Loaded image:', input, tensor.shape);

  log.info('Running FaceAPI detection');
  const result = await faceapi
    .detectAllFaces(tensor as any, optionsSSDMobileNet)
    .withFaceLandmarks();

  for (const face of result) {
    const box = [face.alignedRect.box.x, face.alignedRect.box.y, face.alignedRect.box.width, face.alignedRect.box.height].map((a) => Math.round(a));
    log.data(`Face: ${Math.round(100 * face.detection.score)}% confidence`, 'Box:', box);

    const score = tf.tidy(() => {
      const cropBox: [number, number, number, number] = [
        box[1] / tensor.shape[1],
        box[0] / tensor.shape[2],
        (box[3] + box[1]) / tensor.shape[1],
        (box[2] + box[0]) / tensor.shape[2],
      ];
      log.info('Running Anti-Spoofing detection on cropped image:', cropBox);
      const cropped = tf.image.cropAndResize(tensor, [cropBox], [0], [inputSize, inputSize]);
      const norm = tf.div(cropped, 255);
      const res = antispoofing.execute(norm) as tf.Tensor;
      return res.dataSync()[0];
    });
    log.state(`Real or Fake? ${score > fakeThreshold ? 'Fake' : 'Real'} (${Math.round(100 * score)}%)`);
  }
  tf.dispose(tensor);
}

main();
