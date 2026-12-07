from datetime import datetime
import json
import csv
import os
import random
import numpy as np
import torch

from pathlib import Path
from torch import nn
from torch.nn import functional

import data_preparation
import training_config
from log_config import get_logger
from training_config import LSTMConfig, TransformerConfig

'''
# Set the CUBLAS_WORKSPACE_CONFIG environment variable
# 4096 bytes of workspace
# 8 is the number of streams to use for workspace allocation
'''
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

#DEFAULT_BATCH_SIZE = 256
#DEFAULT_SEED_NUM = 42

logger = get_logger(__name__)


class TrafficWindowDataset:

    def __init__(self, splits):

        self.splits = splits
        self.sampleRows = {}
        self.sensorRows = {}

        for split in splits:
            data = splits[split]
            
            # To find out which samples and sensors are valid
            rows, sensors = np.nonzero(data.validMask)

            self.sampleRows[split] = rows
            self.sensorRows[split] = sensors

    def getBatchCount(self, split, batchSize = training_config.DEFAULT_BATCH_SIZE):

        # judge batchSize whether is a positive integer
        if not isinstance(batchSize, int) or batchSize <= 0:
            raise ValueError('batchSize must be a positive integer')
        
        if split not in self.splits:
            raise ValueError('Split is not prepared: ' + str(split))

        pairCount = len(self.sampleRows[split])

        # Calculate the number of batches, // means round down
        return (pairCount + batchSize - 1) // batchSize


    def shuffleTraining(self, seed = training_config.DEFAULT_SEED):

        if 'train' not in self.splits:
            raise RuntimeError('Call prepare() first')
        
        order = np.arange(len(self.sampleRows['train']))

        rng = np.random.default_rng(seed)
        
        rng.shuffle(order)

        # np array can support assignment operration
        self.sampleRows['train'] = self.sampleRows['train'][order]
        self.sensorRows['train'] = self.sensorRows['train'][order]

    def getBatch(self, split, batchIndex, batchSize = training_config.DEFAULT_BATCH_SIZE):

        count = self.getBatchCount(split, batchSize)
        
        if not isinstance(batchIndex, int) or batchIndex < 0 or batchIndex >= count:
            raise IndexError('batchIndex is out of range')
        
        start = batchIndex * batchSize 
        end = start + batchSize

        rows = self.sampleRows[split][start:end]
        sensors = self.sensorRows[split][start:end]
        
        data = self.splits[split]
        x = data.normalizedX[rows, :, sensors]
        x = np.expand_dims(x, axis = 2)
        y = None
        if data.normalizedY is not None:
            y = data.normalizedY[rows, :, sensors]
            y = np.expand_dims(y, axis = 2)

        features = {}
        for name in data.features:
            features[name] = data.features[name][rows]
        
        return {
            'x': x,
            'y': y,
            'features': features,
            'sampleIndex': rows.copy(),
            'sensorIndex': sensors.copy(),
            'sampleId': data.sampleId[rows],
            'sensorId': data.sensorIds[sensors],
            'timestamps': data.timestamps[rows]}


class ProcessedTrafficData:

    def __init__(self, filePath, requireTargets = True):

        self.load(filePath)
        self.validate(requireTargets)


    def load(self, filePath):

        with np.load(filePath, allow_pickle = False) as raw:

            self.normalizedX = raw['normalizedX'].astype(np.float32)
            self.normalizedY = None

            if 'normalizedY' in raw.files:
                self.normalizedY = raw['normalizedY'].astype(np.float32)

            self.validMask = raw['valid_mask']
            self.timestamps = raw['timestamps']
            self.sensorIds = raw['sensor_ids']
            self.sampleId = raw['sample_id']

            self.features = {}

            if 'feature_time' in raw.files:
                self.features['time'] = raw['feature_time'].astype(np.float32)


    def validate(self, requireTargets = True):

        x = self.normalizedX
        y = self.normalizedY
        
        if x.ndim != 3 or min(x.shape) <= 0:
            raise ValueError('normalizedX must have shape [samples, history, sensors]')
        
        sampleCount = x.shape[0]
        sensorCount = x.shape[2]
        
        if self.validMask.shape != (sampleCount, sensorCount):
            raise ValueError('valid_mask has the wrong shape')
        
        if self.validMask.dtype != np.bool_:
            raise ValueError('valid_mask must contain boolean values')
        
        if self.sensorIds.shape != (sensorCount,):
            raise ValueError('sensor_ids has the wrong shape')
        
        if self.sampleId.shape != (sampleCount,) or self.timestamps.shape != (sampleCount,):
            raise ValueError('Sample metadata has the wrong shape')
        
        validX = np.isfinite(x).all(axis = 1)    
        if not validX[self.validMask].all():
            raise ValueError('Valid inputs contain NaN or infinity')

        if requireTargets and y is None:
            raise ValueError('Training and validation require normalizedY')
        
        if y is not None:
            if y.ndim != 3 or y.shape[0] != sampleCount:
                raise ValueError('normalizedY has the wrong sample dimension')
        
            if y.shape[1] <= 0 or y.shape[2] != sensorCount:
                raise ValueError('normalizedY has the wrong horizon or sensor dimension')
        
            validY = np.isfinite(y).all(axis = 1)
            if not validY[self.validMask].all():
                raise ValueError('Valid targets contain NaN or infinity')

        if 'time' in self.features:
        
            time = self.features['time']
            if time.ndim != 3 or time.shape[:2] != x.shape[:2]:
                raise ValueError('feature_time has the wrong shape')
        
            if time.shape[2] <= 0 or not np.isfinite(time).all():
                raise ValueError('feature_time must contain finite features')


class TrafficLSTM(nn.Module):

    def __init__(self, config, inputSize, history, horizon, sensorCount):
        super().__init__()
        self.inputSize = inputSize
        self.history = history
        self.horizon = horizon

        self.sensorEmbedding = None
        if config.sensorEmbeddingSize > 0:
            self.sensorEmbedding = nn.Embedding(
                num_embeddings = sensorCount,
                embedding_dim = config.sensorEmbeddingSize)
            inputSize += config.sensorEmbeddingSize

        self.lstm = nn.LSTM(
            input_size = inputSize,
            hidden_size = config.hiddenSize,
            num_layers = config.numLayers,
            batch_first = True)

        self.batchNorm = None
        if config.useBatchNorm:
            self.batchNorm = nn.BatchNorm1d(config.hiddenSize)
    
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(config.hiddenSize, horizon)
        self.initializeWeights(config.initialization)

    def initializeWeights(self, method):
        if method == 'default':
            return

        for name, parameter in self.lstm.named_parameters():
            if 'weight_ih' in name:
                for gate in parameter.chunk(4, dim = 0):
                    nn.init.xavier_uniform_(gate)
            
            elif 'weight_hh' in name:
                for gate in parameter.chunk(4, dim = 0):
                    nn.init.orthogonal_(gate)
            else:
                nn.init.zeros_(parameter)
                if 'bias_ih' in name:
                    size = parameter.shape[0] // 4
                    nn.init.ones_(parameter[size:2 * size])

        nn.init.xavier_uniform_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, sensorIndex = None):
        if self.sensorEmbedding is not None:
            if sensorIndex is None:
                raise ValueError('Sensor indices are required')

            # Expand the sensor embedding across all historical time steps
            embedding = self.sensorEmbedding(sensorIndex).unsqueeze(1)
            embedding = embedding.expand(-1, x.shape[1], -1)
            x = torch.cat([x, embedding], dim = 2)

        sequence, state = self.lstm(x)
        hidden = sequence[:, -1, :]
        hidden = self.normalizeHidden(hidden)
        hidden = self.dropout(hidden)
        prediction = self.output(hidden)
        
        return prediction.unsqueeze(2)

    def normalizeHidden(self, hidden):
        batchNorm = self.batchNorm
        training = self.training
        
        if batchNorm is None:
            return hidden
        
        if training and hidden.shape[0] == 1:
            return functional.batch_norm(
                hidden,
                batchNorm.running_mean,
                batchNorm.running_var,
                batchNorm.weight,
                batchNorm.bias,
                training = False,
                eps = batchNorm.eps)
        
        return batchNorm(hidden)


class TrafficTransformer(nn.Module):

    def __init__(self, config, inputSize, history, horizon, sensorCount):
        super().__init__()
        self.inputSize = inputSize
        self.history = history
        self.horizon = horizon

        self.sensorEmbedding = None
        if config.sensorEmbeddingSize > 0:
            self.sensorEmbedding = nn.Embedding(
                num_embeddings = sensorCount,
                embedding_dim = config.sensorEmbeddingSize)
            inputSize += config.sensorEmbeddingSize
        self.inputProjection = nn.Linear(inputSize, config.modelSize)
        self.positionEmbedding = nn.Embedding(history, config.modelSize)
        self.layers = nn.ModuleList()

        for index in range(config.numLayers):
            layer = nn.TransformerEncoderLayer(
                d_model = config.modelSize,
                nhead = config.numHeads,
                dim_feedforward = config.feedforwardSize,
                dropout = config.dropout,
                batch_first = True,
            )
            self.layers.append(layer)
        
        self.batchNorm = None
        if config.useBatchNorm:
            self.batchNorm = nn.BatchNorm1d(config.modelSize)
        self.dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(config.modelSize, horizon)
        self.initializeWeights(config.initialization)

    def initializeWeights(self, method):
        if method == 'default':
            return
        
        for name, parameter in self.named_parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
            elif 'bias' in name:
                nn.init.zeros_(parameter)

    def forward(self, x, sensorIndex = None):
        if self.sensorEmbedding is not None:
            if sensorIndex is None:
                raise ValueError('Sensor indices are required')

            # Expand the sensor embedding across all historical time steps
            embedding = self.sensorEmbedding(sensorIndex).unsqueeze(1)
            embedding = embedding.expand(-1, x.shape[1], -1)
            x = torch.cat([x, embedding], dim = 2)

        positions = torch.arange(x.shape[1], device = x.device)
        sequence = self.inputProjection(x)
        sequence = sequence + self.positionEmbedding(positions).unsqueeze(0)
        
        for layer in self.layers:
            sequence = layer(sequence)
        
        hidden = sequence[:, -1, :]
        hidden = self.normalizeHidden(hidden)
        hidden = self.dropout(hidden)
        
        prediction = self.output(hidden)
        
        return prediction.unsqueeze(2)

    def normalizeHidden(self, hidden):
        batchNorm = self.batchNorm
        training = self.training

        if batchNorm is None:
            return hidden
        
        if training and hidden.shape[0] == 1:
        
            return functional.batch_norm(
                hidden,
                batchNorm.running_mean,
                batchNorm.running_var,
                batchNorm.weight,
                batchNorm.bias,
                training = False,
                eps = batchNorm.eps)
        
        return batchNorm(hidden)


class Trainer:

    def __init__(self, config = None, projectDir = None):
        self.config = config
        
        if projectDir is None:
            projectDir = Path(__file__).resolve().parent.parent
        
        self.projectDir = Path(projectDir)
        self.model = None
        self.dataset = None
        self.mean = None
        self.std = None
        self.sensorIds = None
        self.spatialFeatures = None
        self.spatialMean = None
        self.spatialStd = None
        self.device = torch.device('cpu')
        self.optimizer = None

    def prepareModel(self):
        device = self.config.device
        if device == 'auto':
            device = 'cpu'
        
            if torch.cuda.is_available():
                device = 'cuda'
        
        self.device = torch.device(device)

        self.model = self.createModel(
            self.inputSize, self.history, self.horizon, len(self.sensorIds))
        self.model.to(self.device)
        #self.lossFunction = nn.MSELoss()
        self.lossFunction = nn.L1Loss()

        weights = []
        otherParameters = []
        
        for parameter in self.model.parameters():
            if parameter.ndim > 1:
                weights.append(parameter)
            else:
                otherParameters.append(parameter)
        
        groups = [
            {'params': weights, 'weight_decay': self.config.l2},
            {'params': otherParameters, 'weight_decay': 0.0}]

        self.optimizer = torch.optim.Adam(
            groups,
            lr = self.config.learningRate,
            betas = (self.config.beta1, self.config.beta2))

    def getInput(self, batch):
        time = batch['features'].get(data_preparation.FEATURE_TIME)
        x = self.buildInput(batch['x'], time, batch['sensorIndex'])

        return torch.from_numpy(x).to(self.device)

    def forwardBatch(self, batch):
        x = self.getInput(batch)
        sensorIndex = torch.as_tensor(
            batch['sensorIndex'], dtype = torch.long, device = self.device)

        return self.model(x, sensorIndex)

    def logGradients(self, epoch, batchIndex, batchCount, loss,
                    logInterval = 500):

        gradientNorms = []

        for parameter in self.model.parameters():
            if parameter.grad is not None:
                gradientNorms.append(
                    parameter.grad.detach().norm(2))

        if not gradientNorms:
            raise ValueError('No parameter gradients were computed')

        gradientNorm = torch.stack(gradientNorms).norm(2).item()

        # Check every batch for NaN or infinity
        if not np.isfinite(gradientNorm):
            logger.error(
                'Non-finite gradient: epoch=%s, batch=%s, norm=%s',
                epoch + 1, batchIndex + 1, gradientNorm)
            raise ValueError('Training gradient is not finite')

        # Print the first batch, periodic batches, and the last batch
        if (batchIndex == 0 or (batchIndex + 1) % logInterval == 0
                or batchIndex == batchCount - 1):

            clipping = (
                self.config.gradientClip > 0
                and gradientNorm > self.config.gradientClip)

            logger.info(
                'Gradient: epoch=%s, batch=%s/%s, '
                'loss=%.6f, normBeforeClip=%.6e, clipping=%s',
                epoch + 1,
                batchIndex + 1,
                batchCount,
                loss.item(),
                gradientNorm,
                clipping)

    def trainEpoch(self, epoch):
        self.model.train()
        self.dataset.shuffleTraining(self.config.seed + epoch)
        totalLoss = 0.0
        totalValues = 0

        count = self.dataset.getBatchCount('train', self.config.batchSize)
        for batchIndex in range(count):
            batch = self.dataset.getBatch('train', batchIndex, self.config.batchSize)
            
            y = torch.from_numpy(batch['y']).to(self.device)

            # zero the gradients before the backward pass
            self.optimizer.zero_grad()
            prediction = self.forwardBatch(batch)

            #loss = self.lossFunction(prediction, y)
            scale = torch.as_tensor(
                self.std[batch['sensorIndex']],
                dtype = prediction.dtype,
                device = self.device
            )[:, None, None]

            loss = self.lossFunction(prediction * scale, y * scale)

            if not torch.isfinite(loss):
                raise ValueError('Training loss is not finite')

            loss.backward()

            # Check and log gradients before clipping
            self.logGradients(epoch, batchIndex, count, loss)

            if self.config.gradientClip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradientClip)
            
            # update the model parameters based on the gradients
            self.optimizer.step()

            # Accumulate the sum of absolute errors
            totalLoss += loss.item() * y.numel()

            # Accumulate the number of target values
            totalValues += y.numel()

        if totalValues == 0:
            raise ValueError('No valid training data')
            
        return totalLoss / totalValues

    def validate(self):
        self.model.eval()

        #squaredError = 0.0
        originalSquaredError = 0.0
        absoluteError = 0.0
        percentageError = 0.0

        totalValues = 0
        percentageValues = 0

        # Exclude targets below 1 mph from MAPE
        mapeEpsilon = 1.0

        count = self.dataset.getBatchCount('validation', self.config.batchSize)

        with torch.no_grad():
            for batchIndex in range(count):
        
                batch = self.dataset.getBatch('validation', batchIndex, self.config.batchSize)


                prediction = self.forwardBatch(batch).cpu().numpy()
                target = batch['y'].astype(np.float64)
                error = prediction.astype(np.float64) - target

                # MSE in normalized units
                #squaredError += float(np.square(error).sum())

                sensors = batch['sensorIndex']
                scale = self.std[sensors, None, None].astype(np.float64)
                mean = self.mean[sensors, None, None].astype(np.float64)

                # Convert errors and targets back to mph
                originalError = error * scale
                originalTarget = target * scale + mean

                absoluteError += float(np.abs(originalError).sum())
                originalSquaredError += float(np.square(originalError).sum())
                totalValues += error.size

                # MAPE uses only targets whose absolute value is at least 1 mph
                mask = np.abs(originalTarget) >= mapeEpsilon

                percentageError += float(
                    np.abs(originalError[mask] / originalTarget[mask]).sum())
                percentageValues += int(np.count_nonzero(mask))

        if totalValues == 0:
            raise ValueError('No valid validation data')

        if percentageValues == 0:
            raise ValueError('No validation targets meet the MAPE threshold')

        metrics = {
            #'normalizedMSE': squaredError / totalValues,
            'MAE': absoluteError / totalValues,
            'RMSE': float(np.sqrt(originalSquaredError / totalValues)),
            'MAPE': percentageError / percentageValues * 100.0
        }

        for value in metrics.values():
            if not np.isfinite(value):
                raise ValueError('Validation metrics are not finite')

        return metrics

    def saveCheckpoint(self, epoch, metrics):
        spatialFeatures = None
        spatialMean = None
        spatialStd = None

        if self.spatialFeatures is not None:
            spatialFeatures = torch.from_numpy(self.spatialFeatures)
            spatialMean = torch.from_numpy(self.spatialMean)
            spatialStd = torch.from_numpy(self.spatialStd)

        checkpoint = {
            'formatVersion': 2,
            'modelType': self.config.modelType,
            'experimentName': self.config.experimentName,
            'seed': self.config.seed,
            'selectionMetric': 'validation_MAE_mph',
            'modelState': self.model.state_dict(),
            'optimizerState': self.optimizer.state_dict(),
            'config': self.config.values,
            'inputSize': self.model.inputSize,
            'history': self.model.history,
            'horizon': self.model.horizon,
            'epoch': epoch,
            'metrics': metrics,
            'mean': torch.from_numpy(self.mean),
            'std': torch.from_numpy(self.std),
            'sensorIds': self.sensorIds.tolist(),
            'spatialFeatures': spatialFeatures,
            'spatialMean': spatialMean,
            'spatialStd': spatialStd,
            'torchVersion': str(torch.__version__),
            'numpyVersion': np.__version__}
        
        torch.save(checkpoint, self.checkpointPath)
        
        logger.info('Best model saved: epoch=%s, MAE=%.6f, path=%s', epoch, metrics['MAE'], self.checkpointPath)

    def loadCheckpoint(self):
        checkpoint = torch.load(
            self.checkpointPath, map_location = 'cpu', weights_only = True
        )

        self.bestEpoch = checkpoint['epoch']
        
        if checkpoint['config'] != self.config.values:
            raise ValueError('Checkpoint configuration differs from current configuration')
        
        if checkpoint['inputSize'] != self.model.inputSize:
            raise ValueError('Checkpoint input size differs')
        
        if checkpoint['history'] != self.model.history:
            raise ValueError('Checkpoint history length differs')
        
        if checkpoint['horizon'] != self.model.horizon:
            raise ValueError('Checkpoint forecast horizon differs')
        
        sensorIds = self.dataset.splits['train'].sensorIds
        if not np.array_equal(checkpoint['sensorIds'], sensorIds):
            raise ValueError('Checkpoint sensor order differs')
        
        if not np.array_equal(checkpoint['mean'].numpy(), self.mean):
            raise ValueError('Checkpoint normalization mean differs')
        
        if not np.array_equal(checkpoint['std'].numpy(), self.std):
            raise ValueError('Checkpoint normalization standard deviation differs')
        
        features, mean, std = self.readSpatialFeatures(
            checkpoint, self.config, len(sensorIds))

        if not all(np.array_equal(saved, current) for saved, current in [
                (features, self.spatialFeatures),
                (mean, self.spatialMean), (std, self.spatialStd)]):
            raise ValueError('Checkpoint spatial features differ')

        self.model.load_state_dict(checkpoint['modelState'])
        
        self.model.eval()
        
        logger.info('Best model restored: %s', self.checkpointPath)
        
        return checkpoint['metrics']

    def train(self):
        self.config.save(self.configPath)
        logger.info('Training started: epochs = %s, batchSize = %s', self.config.epochs, self.config.batchSize)

        bestLoss = float('inf')
        records = []
        
        for epoch in range(self.config.epochs):
            trainLoss = self.trainEpoch(epoch)
            metrics = self.validate()
        
            record = {
                'epoch': epoch + 1,
                'trainMAE': trainLoss,
                #'trainMSE': trainLoss,
                #'MSE': metrics['normalizedMSE'],
                'MAE': metrics['MAE'],
                'RMSE': metrics['RMSE'],
                'MAPE': metrics['MAPE']}
            
            records.append(record)
        
            #logger.info(
            #    'Epoch %s/%s: trainMSE=%.6f, MSE=%.6f, MAE=%.6f, RMSE=%.6f, MAPE=%.4f%%',
            #    epoch + 1, self.config.epochs, trainLoss,
            #    metrics['normalizedMSE'], metrics['MAE'], metrics['RMSE'], metrics['MAPE'])
            
            logger.info(
                'Epoch %s/%s: trainMAE=%.6f, MAE=%.6f, RMSE=%.6f, MAPE=%.4f%%',
                epoch + 1, self.config.epochs, trainLoss,
                metrics['MAE'], metrics['RMSE'], metrics['MAPE'])
			
            if metrics['MAE'] < bestLoss:
                bestLoss = metrics['MAE']
                self.saveCheckpoint(epoch + 1, metrics)
            
            with open(self.historyPath, 'w', encoding = 'utf-8') as file:
                json.dump(records, file, indent = 4, allow_nan = False)
        
        metrics = self.loadCheckpoint()
        
        logger.info('Training finished: best validation MAE=%.6f', metrics['MAE'])
        
        return metrics

    def predict(self, save = True, batchSize = None):
        if self.model is None or self.dataset is None:
            raise RuntimeError('Load the model and test data before prediction')
        
        if 'test_features' not in self.dataset.splits:
            raise ValueError('Test data is not prepared')

        if batchSize is None:
            batchSize = self.config.batchSize
        
        if type(batchSize) is not int or batchSize <= 0:
            raise ValueError('batchSize must be a positive integer')

        if save and not hasattr(self, 'predictionPath'):
            raise RuntimeError('Prepare predictionPath before saving predictions')

        self.model.eval()
        
        data = self.dataset.splits['test_features']
        
        shape = (
            data.normalizedX.shape[0],
            self.model.horizon,
            data.normalizedX.shape[2])
        
        predictions = np.full(shape, np.nan, dtype = np.float32)
        count = self.dataset.getBatchCount('test_features', batchSize)
        
        logger.info(
            'Prediction started: batches=%s, device=%s',
            count, self.device)

        with torch.no_grad():
            for batchIndex in range(count):
                batch = self.dataset.getBatch(
                    'test_features', batchIndex, batchSize
                )
                normalized = self.forwardBatch(batch).cpu().numpy()

                rows = batch['sampleIndex']
                sensors = batch['sensorIndex']

                if normalized.shape != (len(rows), self.model.horizon, 1):
                    raise ValueError('Model predictions have the wrong shape')

                # Convert normalized predictions back to original speeds
                values = (
                    normalized[:, :, 0] * self.std[sensors, None]
                    + self.mean[sensors, None]
                )

                if not np.isfinite(values).all():
                    raise ValueError('Predictions contain NaN or infinity')

                predictions[rows, :, sensors] = values

                if (batchIndex + 1) % 100 == 0 or batchIndex + 1 == count:
                    logger.info(
                        'Prediction progress: %s/%s batches',
                        batchIndex + 1, count
                    )

        logger.info('Prediction finished: shape=%s', predictions.shape)

        # Return the array directly when saving is disabled
        if not save:
            return predictions

        filePath = self.predictionPath
        np.savez_compressed(
            filePath,
            Y_pred = predictions,
            valid_mask = data.validMask,
            timestamps = data.timestamps,
            sensor_ids = data.sensorIds,
            sample_id = data.sampleId)

        logger.info('Predictions saved: %s', filePath)
        
        return filePath

    def createModel(self, inputSize, history, horizon, sensorCount):
        config = self.config
        if config.modelType == 'lstm':
            return TrafficLSTM(config, inputSize, history, horizon, sensorCount)
        
        if config.modelType == 'transformer':
            return TrafficTransformer(config, inputSize, history, horizon, sensorCount)
        
        raise ValueError('Unknown model type')

    def buildInput(self, x, timeFeatures, sensorIndices = None):
        config = self.config
        indices = config.getTimeFeatureIndices()

        if indices:
            if timeFeatures is None:
                raise ValueError('This model requires time features')
        
            if timeFeatures.shape != (x.shape[0], x.shape[1], 3):
                raise ValueError('Time features must have shape [batch, history, 3]')
        
            selected = timeFeatures[:, :, indices]
            if not np.isfinite(selected).all():
                raise ValueError('Time features must be finite')
        
            x = np.concatenate([x, selected], axis = 2)

        if config.sensorMetadataPath is not None:
            if self.spatialFeatures is None:
                raise ValueError('This model requires spatial features')

            sensorIndices = np.asarray(sensorIndices)
            if sensorIndices.shape != (x.shape[0],) or sensorIndices.dtype.kind not in 'iu':
                raise ValueError('Sensor indices must contain one integer per sample')

            if np.any(sensorIndices < 0) or np.any(sensorIndices >= len(self.spatialFeatures)):
                raise ValueError('Sensor indices are outside the saved sensor order')

            spatial = self.spatialFeatures[sensorIndices]
            spatial = np.broadcast_to(spatial[:, None, :], (x.shape[0], x.shape[1], 2))
            x = np.concatenate([x, spatial], axis = 2)
        
        return x

    def validateSplits(self):
        splits = self.splits
        config = self.config
        mean = self.mean
        std = self.std
        sensorIds = self.sensorIds
        train = splits['train']
        history = train.normalizedX.shape[1]
        horizon = train.normalizedY.shape[1]
        sensorCount = train.normalizedX.shape[2]
        indices = config.getTimeFeatureIndices()
        inputSize = 1 + len(indices)

        if config.sensorMetadataPath is not None:
            if self.spatialFeatures is None or self.spatialFeatures.shape != (sensorCount, 2):
                raise ValueError('Spatial features must have shape [sensors, 2]')

            if not np.isfinite(self.spatialFeatures).all():
                raise ValueError('Spatial features must be finite')
            inputSize += 2

        if mean.shape != (sensorCount,) or std.shape != (sensorCount,):
            raise ValueError('Normalization parameters have the wrong shape')
        
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError('Normalization parameters must be finite')
        
        if np.any(std <= 0):
            raise ValueError('Standard deviations must be positive')
        
        previousEnd = None
        
        for split in ['train', 'validation', 'test_features']:
            data = splits[split]
            if not np.array_equal(data.sensorIds, sensorIds):
                raise ValueError('Sensor IDs or order differ: ' + split)
        
            if data.normalizedX.shape[1] != history:
                raise ValueError('History lengths differ: ' + split)
        
            if data.normalizedY is not None:
        
                if data.normalizedY.shape[1] != horizon:
                    raise ValueError('Forecast horizons differ: ' + split)
        
            if indices:
        
                if 'time' not in data.features:
                    raise ValueError('Missing time features: ' + split)
        
                if data.features['time'].shape[2] != 3:
                    raise ValueError('Expected time features in order: sin, cos, weekend')
        
            if split != 'test_features' and not data.validMask.any():
                raise ValueError('No valid data: ' + split)
        
            if data.timestamps.dtype.kind != 'M' or np.isnat(data.timestamps).any():
                raise ValueError('Invalid timestamps: ' + split)
        
            if np.any(data.timestamps[1:] <= data.timestamps[:-1]):
                raise ValueError('Timestamps must increase: ' + split)
        
            if previousEnd is not None and data.timestamps[0] <= previousEnd:
                raise ValueError('Data splits are not in chronological order')
        
            previousEnd = data.timestamps[-1]
        
        return inputSize, history, horizon

    def setSeed(self):
        seed = self.config.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def predictBatch(self, x, sensorIndices, timeFeatures = None):
        model = self.model
        if model is None:
            raise RuntimeError('Load or train a model before prediction')
        
        x = np.asarray(x, dtype = np.float32)
        sensorIndices = np.asarray(sensorIndices)
        
        if x.ndim != 3 or x.shape[1:] != (model.history, 1):
            raise ValueError('x must have shape [batch, history, 1]')
        
        if x.shape[0] == 0 or not np.isfinite(x).all():
            raise ValueError('x must contain valid finite speed values')
        
        if sensorIndices.shape != (x.shape[0],) or sensorIndices.dtype.kind not in 'iu':
            raise ValueError('sensorIndices must contain one integer per sample')
        
        sensorCount = len(self.sensorIds)
        
        if np.any(sensorIndices < 0) or np.any(sensorIndices >= sensorCount):
            raise ValueError('sensorIndices are outside the saved sensor order')
        
        mean = self.mean[sensorIndices, None, None]
        std = self.std[sensorIndices, None, None]
        normalized = (x - mean) / std
        
        if timeFeatures is not None:
            timeFeatures = np.asarray(timeFeatures, dtype = np.float32)
        
        inputs = self.buildInput(normalized, timeFeatures, sensorIndices)
        device = next(model.parameters()).device
        model.eval()
        
        sensorIndex = torch.as_tensor(
            sensorIndices, dtype = torch.long, device = device)
        with torch.no_grad():
            prediction = model(
                torch.from_numpy(inputs).to(device), sensorIndex).cpu().numpy()
        
        prediction = prediction * std + mean
        
        if not np.isfinite(prediction).all():
            raise ValueError('Predictions contain NaN or infinity')
        
        return prediction


    def loadSpatialFeatures(self):

        self.spatialFeatures = None
        self.spatialMean = None
        self.spatialStd = None

        if self.config.sensorMetadataPath is None:
            return

        filePath = self.projectDir / self.config.sensorMetadataPath
        logger.info('Loading sensor metadata: %s', filePath)

        coordinatesById = {}
        coordinatesByIndex = {}

        with open(filePath, 'r', encoding = 'utf-8-sig', newline = '') as file:
            reader = csv.DictReader(file)
            fields = {'sensor_id', 'sensor_index', 'latitude', 'longitude'}
            if not fields.issubset(reader.fieldnames or []):
                raise ValueError('Sensor metadata fields are missing')

            for row in reader:
                sensorId = row['sensor_id'].strip()
                sensorIndex = row['sensor_index'].strip()
                if not sensorId or not sensorIndex:
                    raise ValueError('Sensor metadata contains an empty sensor ID')
                if sensorId in coordinatesById or sensorIndex in coordinatesByIndex:
                    raise ValueError('Duplicate sensor ID in metadata')

                latitude = float(row['latitude'])
                longitude = float(row['longitude'])
                if not np.isfinite([latitude, longitude]).all():
                    raise ValueError('Sensor coordinates must be finite')
                if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                    raise ValueError('Sensor coordinates are out of range')

                coordinatesById[sensorId] = (latitude, longitude)
                coordinatesByIndex[sensorIndex] = (latitude, longitude)

        # Match the saved sensor order rather than the CSV row order
        sensorIds = [str(sensorId).strip() for sensorId in self.sensorIds]
        if len(set(sensorIds)) != len(sensorIds):
            raise ValueError('Sensor IDs must be unique')

        if all(sensorId in coordinatesById for sensorId in sensorIds):
            coordinatesBySensor = coordinatesById
        elif all(sensorId in coordinatesByIndex for sensorId in sensorIds):
            coordinatesBySensor = coordinatesByIndex
        else:
            raise ValueError('Sensor metadata does not match the dataset sensor IDs')

        coordinates = np.asarray(
            [coordinatesBySensor[sensorId] for sensorId in sensorIds],
            dtype = np.float64)

        # Normalize latitude and longitude independently
        self.spatialMean = np.mean(coordinates, axis = 0, dtype = np.float64)
        self.spatialStd = np.std(coordinates, axis = 0, dtype = np.float64)
        self.spatialStd[self.spatialStd < 0.00000001] = 1.0
        self.spatialFeatures = (
            (coordinates - self.spatialMean) / self.spatialStd).astype(np.float32)

        logger.info('Spatial features loaded: shape=%s', self.spatialFeatures.shape)

    def readSpatialFeatures(self, checkpoint, config, sensorCount):

        features = checkpoint['spatialFeatures']
        mean = checkpoint['spatialMean']
        std = checkpoint['spatialStd']

        if config.sensorMetadataPath is None:
            if any(value is not None for value in [features, mean, std]):
                raise ValueError('Unexpected saved spatial features')
            return None, None, None

        if not all(torch.is_tensor(value) for value in [features, mean, std]):
            raise ValueError('Saved spatial features are missing')

        features = features.numpy()
        mean = mean.numpy()
        std = std.numpy()

        if features.shape != (sensorCount, 2) or mean.shape != (2,) or std.shape != (2,):
            raise ValueError('Saved spatial features have the wrong shape')
        if not all(np.isfinite(value).all() for value in [features, mean, std]):
            raise ValueError('Saved spatial features must be finite')
        if np.any(std <= 0):
            raise ValueError('Saved spatial standard deviations must be positive')

        return features.astype(np.float32), mean, std

    def loadData(self):

        dataDir = self.projectDir / self.config.dataDir
        logger.info('Loading processed data: %s', dataDir)
        
        self.splits = {}
        self.splits['train'] = ProcessedTrafficData(dataDir / 'train.npz')
        self.splits['validation'] = ProcessedTrafficData(dataDir / 'validation.npz')
        self.splits['test_features'] = ProcessedTrafficData(
            dataDir / 'test_features.npz', requireTargets = False)
        
        with np.load(dataDir / 'norm_params.npz', allow_pickle = False) as raw:
            self.mean = raw['mean'].astype(np.float32)
            self.std = raw['std'].astype(np.float32)
            self.sensorIds = raw['sensor_ids']
           
            if 'method' in raw.files and raw['method'].item() != data_preparation.NORMALIZE_METHOD:
                raise ValueError('Only zscore normalization is supported')
        
        self.loadSpatialFeatures()
        self.inputSize, self.history, self.horizon = self.validateSplits()
        
        self.dataset = TrafficWindowDataset(self.splits)

        for name, data in self.splits.items():
            logger.info('Data loaded: split=%s, shape=%s, validPairs=%s', name, data.normalizedX.shape, int(data.validMask.sum()))

    def preparePaths(self, runName):
        self.config.validateName(runName)
        directory = self.projectDir / self.config.checkpointDir / self.config.modelType
        name = self.config.experimentName + '_' + runName

        self.checkpointPath = directory / (name + '.pt')
        self.configPath = directory / (name + '.json')
        self.historyPath = directory / (name + '_history.json')
        self.metricsPath = directory / (name + '_metrics.json')
        self.predictionPath = directory / (name + '_predictions.npz')

        return [
            self.checkpointPath,
            self.configPath,
            self.historyPath,
            self.metricsPath,
            self.predictionPath]

    def run(self, experimentName = None, seed = None, runName = None):
        if runName is None:
            runName = datetime.now().strftime('%Y%m%d_%H%M%S')

        try:
            if self.config is None or self.config.settings is None:
                raise ValueError('Load an experiment configuration before training')
            
            name = self.config.selectExperiments(experimentName)[0]
            if seed is None:
                seed = self.config.settings['parameters']['seed']

            config = self.config.createExperiment(name, seed)
            trainer = Trainer(config, self.projectDir)
            paths = trainer.preparePaths(runName)
            outputPaths = set()

            for path in paths:
                resolved = path.resolve()
                if resolved in outputPaths:
                    raise ValueError('Output paths must be different: ' + str(path))
            
                if path.exists():
                    raise FileExistsError('Output already exists; choose another runName: ' + str(path))
                outputPaths.add(resolved)

            logger.info('Training runs: %s', 1)
        
        except Exception:
            logger.exception('Training setup failed')
            raise

        trainer.runExperiment()

        return [trainer.checkpointPath]

    def runExperiment(self):          
        
        try:
            logger.info('Experiment started: model=%s, experiment=%s, seed=%s', 
                        self.config.modelType, self.config.experimentName, self.config.seed)
            
            self.checkpointPath.parent.mkdir(parents = True, exist_ok = True)   
            self.setSeed()
            self.loadData()
            self.prepareModel()
            
            logger.info('Model created: device=%s, inputSize=%s, history=%s, horizon=%s', 
                        self.device, self.inputSize, self.history, self.horizon)

            metrics = self.train()

            with open(self.metricsPath, 'w', encoding = 'utf-8') as file:
                json.dump(
                        {
                            'epoch': self.bestEpoch,
                            'metrics': {
                                'MAE': metrics['MAE'],
                                'RMSE': metrics['RMSE'],
                                'MAPE': f"{metrics['MAPE']:.4f}%"}},
                        file,
                        indent = 4,
                        allow_nan = False)

            # self.predict()
            logger.info('Experiment finished: %s', self.checkpointPath)

        except Exception:
            logger.exception('Experiment failed')
            raise

    def loadModel(self, filePath, device = 'cpu'):

        logger.info('Loading model: %s', filePath)
        checkpoint = torch.load(filePath, map_location = 'cpu', weights_only = True)

        if checkpoint.get('formatVersion') != 2:
            raise ValueError('Unsupported model file format')
        
        if checkpoint['modelType'] == 'lstm':
            config = LSTMConfig()
        elif checkpoint['modelType'] == 'transformer':
            config = TransformerConfig()
        else:
            raise ValueError('Unknown saved model type')
        
        config.restore(checkpoint['config'])
        #configPath = Path(filePath).with_suffix('.json')
        #with open(configPath, 'r', encoding='utf-8') as file:
        #    config.restore(json.load(file))

        inputSize = 1 + len(config.getTimeFeatureIndices())
        if config.sensorMetadataPath is not None:
            inputSize += 2

        if checkpoint['inputSize'] != inputSize:
            raise ValueError('Saved input size differs from saved feature settings')
        
        mean = checkpoint['mean'].numpy()
        std = checkpoint['std'].numpy()
        
        sensorIds = np.asarray(checkpoint['sensorIds'])
        sensorCount = len(sensorIds)
        
        if mean.shape != (sensorCount,) or std.shape != (sensorCount,):
            raise ValueError('Saved normalization parameters have the wrong shape')
        
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError('Saved normalization parameters are invalid')
        
        self.spatialFeatures, self.spatialMean, self.spatialStd = self.readSpatialFeatures(
            checkpoint, config, sensorCount)

        self.config = config
        self.inputSize = checkpoint['inputSize']
        self.history = checkpoint['history']
        self.horizon = checkpoint['horizon']
        self.device = torch.device(device)
        
        self.model = self.createModel(
            self.inputSize, self.history, self.horizon, sensorCount)
        self.model.load_state_dict(checkpoint['modelState'])
        self.model.to(self.device)

        # Set the model to evaluation mode
        self.model.eval()
        self.mean = mean
        self.std = std
        self.sensorIds = sensorIds
        self.dataset = None
        self.optimizer = None
        logger.info('Model loaded: type=%s, experiment=%s, epoch=%s', config.modelType, config.experimentName, checkpoint['epoch'])
        
        return self.model


'''
def main():
    projectDir = Path(__file__).resolve().parent.parent
    
    #config = LSTMConfig()
    #config.load(projectDir / 'config/lstm.json')
    
    config = TransformerConfig()
    config.load(projectDir / 'config/transformer.json')
    
    trainer = Trainer(config)
    trainer.run()
'''

def trainModel(configPath, outputDir = 'checkpoints'):
    
    projectDir = Path(__file__).resolve().parent.parent
    configPath = Path(configPath).expanduser()

    if not configPath.is_absolute():
        configPath = projectDir / configPath 
    outputDir = Path(outputDir).expanduser()
    
    if not outputDir.is_absolute():
        outputDir = projectDir / outputDir 
    outputDir = outputDir.resolve()

    try:
        if outputDir.exists() and not outputDir.is_dir():
            raise NotADirectoryError('Output must be a directory: ' + str(outputDir))
        
        with open(configPath, 'r', encoding = 'utf-8') as file:
            settings = json.load(file)
        
        if not isinstance(settings, dict):
            raise ValueError('Configuration must be a JSON object')

        modelType = settings.get('modelType')
        if modelType == 'lstm':
            config = LSTMConfig()
        elif modelType == 'transformer':
            config = TransformerConfig()
        else:
            raise ValueError('Unknown model type: ' + str(modelType))

        config.load(configPath)

        # Update settings too, because Trainer.run creates a new experiment
        config.settings['parameters']['checkpointDir'] = str(outputDir)
        config.applyExperiment(config.experimentName, config.seed)

        trainer = Trainer(config, projectDir)
        
        return trainer.run()
    
    except Exception:
        logger.exception('Training failed')
        raise

def main():
    trainModel('config/transformer.json', 'checkpoints')

if __name__ == '__main__':
    main()
