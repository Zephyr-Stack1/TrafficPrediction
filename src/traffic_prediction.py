import csv
import re
from pathlib import Path

import numpy as np
import torch

from log_config import get_logger
from data_preparation import TrafficWindowDataset
from traffic_training import ProcessedTrafficData, Trainer


logger = get_logger(__name__)


class TrafficPredictor:

    def __init__(self, checkpointPath, dataDir, batchSize = 256, device = 'auto'):
        if type(batchSize) is not int or batchSize <= 0:
            raise ValueError('batchSize must be a positive integer')
        if device not in ['auto', 'cpu', 'cuda']:
            raise ValueError('device must be auto, cpu or cuda')
        self.checkpointPath = Path(checkpointPath)
        self.dataDir = Path(dataDir)
        self.batchSize = batchSize
        self.device = device
        self.trainer = Trainer()
        self.data = None
        self.dataset = None

    def loadModel(self):
        device = self.device
        if device == 'auto':
            device = 'cpu'
            if torch.cuda.is_available():
                device = 'cuda'
        logger.info('Loading prediction model: %s', self.checkpointPath)
        self.trainer.loadModel(self.checkpointPath, device = device)

    def loadData(self):
        if self.trainer.model is None:
            raise RuntimeError('Load the model before loading test data')
        filePath = self.dataDir / 'test_features.npz'
        data = ProcessedTrafficData(filePath, requireTargets = False)
        trainer = self.trainer
        if data.normalizedX.shape[1] != trainer.history:
            raise ValueError('Test history length differs from the saved model')
        if not np.array_equal(data.sensorIds, trainer.sensorIds):
            raise ValueError('Test sensor IDs or order differ from the saved model')
        if len(np.unique(data.sampleId)) != len(data.sampleId):
            raise ValueError('Test sample IDs must be unique')
        if trainer.config.getTimeFeatureIndices():
            if 'time' not in data.features:
                raise ValueError('This model requires processed time features')
            if data.features['time'].shape[2] != 3:
                raise ValueError('Expected time features in order: sin, cos, weekend')

        with np.load(self.dataDir / 'norm_params.npz', allow_pickle = False) as raw:
            mean = raw['mean'].astype(np.float32)
            std = raw['std'].astype(np.float32)
            sensorIds = raw['sensor_ids']
            if 'method' in raw.files and raw['method'].item() != 'zscore':
                raise ValueError('Only zscore normalization is supported')
        if not np.array_equal(sensorIds, trainer.sensorIds):
            raise ValueError('Normalization sensor order differs from the saved model')
        if not np.array_equal(mean, trainer.mean) or not np.array_equal(std, trainer.std):
            raise ValueError('Processed normalization differs from the saved model')

        self.data = data
        self.dataset = TrafficWindowDataset({'test_features': data})
        logger.info('Test data loaded: shape=%s, validPairs=%s', data.normalizedX.shape, int(data.validMask.sum()))

    def predict(self):
        if self.dataset is None or self.trainer.model is None:
            raise RuntimeError('Load the model and test data before prediction')
        trainer = self.trainer
        sampleCount = self.data.normalizedX.shape[0]
        sensorCount = self.data.normalizedX.shape[2]
        predictions = np.full(
            (sampleCount, trainer.horizon, sensorCount),
            np.nan,
            dtype = np.float32,
        )
        count = self.dataset.getBatchCount('test_features', self.batchSize)
        trainer.model.eval()
        logger.info('Prediction started: batches=%s, device=%s', count, trainer.device)
        with torch.no_grad():
            for batchIndex in range(count):
                batch = self.dataset.getBatch('test_features', batchIndex, self.batchSize)
                inputs = trainer.getInput(batch)
                values = trainer.model(inputs).cpu().numpy()
                rows = batch['sampleIndex']
                sensors = batch['sensorIndex']
                if values.shape != (len(rows), trainer.horizon, 1):
                    raise ValueError('Model predictions have the wrong shape')
                mean = trainer.mean[sensors, None, None]
                std = trainer.std[sensors, None, None]
                values = values * std + mean
                if not np.isfinite(values).all():
                    raise ValueError('Model predictions contain NaN or infinity')
                predictions[rows, :, sensors] = values[:, :, 0]
                if (batchIndex + 1) % 100 == 0 or batchIndex + 1 == count:
                    logger.info('Prediction progress: %s/%s batches', batchIndex + 1, count)
        logger.info('Prediction finished: shape=%s', predictions.shape)
        return predictions

    def run(self):
        try:
            self.loadModel()
            self.loadData()
            predictions = self.predict()
            return predictions, self.data.sampleId.copy()
        except Exception:
            logger.exception('Traffic prediction failed')
            raise


class SubmissionWriter:

    def __init__(self, templatePath):
        self.templatePath = Path(templatePath)
        self.rows = None

    def build(self, predictions, sampleIds):
        self.rows = None
        if predictions.ndim != 3 or min(predictions.shape) <= 0:
            raise ValueError('Predictions must have shape [samples, horizon, sensors]')
        if predictions.dtype.kind not in 'fiu':
            raise ValueError('Predictions must contain real numbers')
        sampleIds = np.asarray(sampleIds).astype(str)
        if sampleIds.shape != (predictions.shape[0],):
            raise ValueError('Sample IDs do not match the predictions')
        sampleRows = {}
        for index, sampleId in enumerate(sampleIds):
            if sampleId in sampleRows:
                raise ValueError('Duplicate sample ID: ' + sampleId)
            sampleRows[sampleId] = index

        rows = []
        seenIds = set()
        pattern = re.compile(r'^(sample_\d+)_sensor_(\d+)_h(\d+)$')
        with open(self.templatePath, 'r', encoding = 'utf-8-sig', newline = '') as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != ['Id', 'Prediction']:
                raise ValueError('Template columns must be Id,Prediction')
            for row in reader:
                identifier = row['Id']
                match = pattern.fullmatch(identifier)
                if match is None:
                    raise ValueError('Invalid submission ID: ' + identifier)
                if identifier in seenIds:
                    raise ValueError('Duplicate submission ID: ' + identifier)
                seenIds.add(identifier)
                sampleId = match.group(1)
                sensorIndex = int(match.group(2))
                futureIndex = int(match.group(3)) - 1
                if sampleId not in sampleRows:
                    raise ValueError('Unknown sample in template: ' + sampleId)
                if sensorIndex >= predictions.shape[2]:
                    raise ValueError('Sensor index is out of range: ' + identifier)
                if futureIndex < 0 or futureIndex >= predictions.shape[1]:
                    raise ValueError('Forecast step is out of range: ' + identifier)
                sampleIndex = sampleRows[sampleId]
                value = float(predictions[sampleIndex, futureIndex, sensorIndex])
                rows.append([identifier, value])

        self.rows = rows
        self.validate()
        logger.info('Submission built from template: rows=%s', len(self.rows))

    def validate(self):
        if not self.rows:
            raise ValueError('Build a nonempty submission before saving')
        outsideCount = 0
        for identifier, value in self.rows:
            if not np.isfinite(value):
                raise ValueError('Required prediction is missing or nonfinite: ' + identifier)
            if value < 0 or value > 100:
                outsideCount += 1
        if outsideCount > 0:
            logger.warning('Predictions outside 0 to 100 mph: %s', outsideCount)

    def save(self, filePath):
        self.validate()
        filePath = Path(filePath)
        filePath.parent.mkdir(parents = True, exist_ok = True)
        with open(filePath, 'x', encoding = 'utf-8', newline = '') as file:
            writer = csv.writer(file)
            writer.writerow(['Id', 'Prediction'])
            writer.writerows(self.rows)
        logger.info('Submission saved: %s, rows=%s', filePath, len(self.rows))
        return filePath


def main():
    projectDir = Path(__file__).resolve().parent.parent
    checkpointPath = projectDir / 'checkpoints/lstm/full_seed_42_run_01.pt'
    dataDir = projectDir / 'processed'
    templatePath = projectDir / 'data/sample_submission.csv'
    submissionNumber = 1

    try:
        predictor = TrafficPredictor(checkpointPath, dataDir)
        predictions, sampleIds = predictor.run()
        modelType = predictor.trainer.config.modelType
        fileName = modelType + '_' + str(submissionNumber) + '_submission.csv'
        outputPath = projectDir / 'submissions' / fileName
        writer = SubmissionWriter(templatePath)
        writer.build(predictions, sampleIds)
        writer.save(outputPath)
        print('Submission saved: ' + str(outputPath))
    except Exception:
        logger.exception('Submission generation failed')
        raise


if __name__ == '__main__':
    main()
