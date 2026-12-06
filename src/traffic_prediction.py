import csv
import re
from pathlib import Path

import numpy as np
import torch

from log_config import get_logger

from traffic_training import Trainer
from traffic_training import TrafficWindowDataset
from traffic_training import ProcessedTrafficData


TEST_SET_FEATURES_NPZ = 'test_features.npz'
SUBMISSION_CSV_FILE = 'submission.csv'
SAMPLE_SUBMISSION_CSV_FILE = 'data/sample_submission.csv'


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

    def loadModel(self):
        device = self.device
        if device == 'auto':
            device = 'cpu'
            if torch.cuda.is_available():
                device = 'cuda'

        self.data = None
        self.trainer.loadModel(self.checkpointPath, device = device)

    def loadData(self):
        trainer = self.trainer
        if trainer.model is None:
            raise RuntimeError('Load the model before loading test data')

        # Clear previously loaded data before validating a new test split
        self.data = None
        trainer.dataset = None
        filePath = self.dataDir / TEST_SET_FEATURES_NPZ
        
        data = ProcessedTrafficData(filePath, requireTargets = False)
        self.validateData(data)

        self.data = data
        trainer.dataset = TrafficWindowDataset({'test_features': data})
        
        logger.info('Test data loaded: shape=%s, validPairs=%s',
                    data.normalizedX.shape, int(data.validMask.sum()))

    def validateData(self, data):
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

        # The processed inputs must use the training checkpoint's normalization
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

    def predict(self):
        if self.data is None:
            raise RuntimeError('Load the model and test data before prediction')

        # Reuse batching, feature selection and inverse normalization from Trainer
        return self.trainer.predict(save = False, batchSize = self.batchSize)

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
        predictions = np.asarray(predictions)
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
                if not isinstance(identifier, str) or None in row or row['Prediction'] is None:
                    raise ValueError('Template rows must contain Id,Prediction')
        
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
        
        with open(filePath, 'w', encoding = 'utf-8', newline = '') as file:
            writer = csv.writer(file)
            writer.writerow(['Id', 'Prediction'])
            writer.writerows(self.rows)

        logger.info('Submission saved: %s, rows=%s', filePath, len(self.rows))
        return filePath


'''
def main():
    projectDir = Path(__file__).resolve().parent.parent

    # Replace this path with the checkpoint to submit
    checkpointPath = projectDir / 'checkpoints/lstm/full_20261206_045100.pt'
    dataDir = projectDir / 'processed'
    templatePath = projectDir / SAMPLE_SUBMISSION_CSV_FILE
    outputPath = projectDir / 'submissions' / SUBMISSION_CSV_FILE

    try:
        logger.info('Prediction script: %s', Path(__file__).resolve())
        logger.info('Submission template: %s', templatePath)
        logger.info('Submission output: %s', outputPath)

        # Check required files before running model prediction
        if not templatePath.is_file():
            raise FileNotFoundError(
                'Submission template not found: ' + str(templatePath)
                + '. Copy the original data/sample_submission.csv from the project repository here.'
            )

        for filePath in [checkpointPath,
                         dataDir / TEST_SET_FEATURES_NPZ,
                         dataDir / 'norm_params.npz']:
            if not filePath.is_file():
                raise FileNotFoundError('Required file not found: ' + str(filePath))

        predictor = TrafficPredictor(checkpointPath, dataDir)
        predictions, sampleIds = predictor.run()

        writer = SubmissionWriter(templatePath)
        writer.build(predictions, sampleIds)
        writer.save(outputPath)

        print('Submission saved: ' + str(outputPath))

    except Exception:
        logger.exception('Submission generation failed')
        raise
'''

def predictTraffic(checkpointPath, outputDir = './submission'):
    projectDir = Path(__file__).resolve().parent.parent

    checkpointPath = projectDir / Path(checkpointPath).expanduser()
    dataDir = projectDir / 'processed'
    templatePath = projectDir / SAMPLE_SUBMISSION_CSV_FILE
    outputPath = projectDir / Path(outputDir).expanduser() / SUBMISSION_CSV_FILE

    try:
        logger.info('Prediction script: %s', Path(__file__).resolve())
        logger.info('Submission template: %s', templatePath)
        logger.info('Submission output: %s', outputPath)

        # Check required files before running model prediction
        if not templatePath.is_file():
            raise FileNotFoundError(
                'Submission template not found: ' + str(templatePath)
                + '. Copy the original data/sample_submission.csv from the project repository here.'
            )

        for filePath in [dataDir / TEST_SET_FEATURES_NPZ,
                         dataDir / 'norm_params.npz']:
            if not filePath.is_file():
                raise FileNotFoundError('Required file not found: ' + str(filePath))

        predictor = TrafficPredictor(checkpointPath, dataDir)
        predictions, sampleIds = predictor.run()

        writer = SubmissionWriter(templatePath)
        writer.build(predictions, sampleIds)
        outputPath = writer.save(outputPath)

        print('Submission saved: ' + str(outputPath))
        return outputPath
    except Exception:
        logger.exception('Submission generation failed')
        raise

def main():
    predictTraffic('checkpoints/lstm/full_20261206_045100.pt')

if __name__ == '__main__':
    main()
