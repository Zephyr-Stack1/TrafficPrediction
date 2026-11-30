import copy
import json
import math
import re
from pathlib import Path

from log_config import get_logger

logger = get_logger(__name__)

FULL_EXPERIMENT_NAME = "full"
ABLATION_EXPERIMENT_NAME = "ablation"

class TrainingConfig:

    def __init__(self):

        self.defaults = {
            'seed': 42,
            'dataDir': 'processed',
            'checkpointDir': 'checkpoints',
            'batchSize': 256,
            'epochs': 20,
            'learningRate': 0.001,
            'beta1': 0.9,
            'beta2': 0.999,
            'useL2': True,
            'l2': 0.0001,
            'useGradientClip': True,
            'gradientClip': 1.0,
            'device': 'auto',
            'useTimeOfDay': True,
            'useWeekend': True,
            'useDropout': True,
            'dropout': 0.1,
            'useBatchNorm': False,
            'initialization': 'xavier',
            #'numLayers': 1,
        }
        self.settings = None

    def load(self, filePath):

        logger.info('Reading configuration: %s', filePath)   
        with open(filePath, 'r', encoding = 'utf-8') as file:
            settings = json.load(file)
        
        self.validateSettings(settings)
        self.settings = settings
        self.applyExperiment(self.selectExperiments()[0], settings['parameters']['seed'])    
        logger.info('Configuration loaded: model = %s', self.modelType)

    def createExperiment(self, experimentName, seed):
        # deepcopy is used to avoid modifying 
        # the original configuration when applying an experiment
        config = copy.deepcopy(self)
        config.applyExperiment(experimentName, seed)
        return config

    def applyExperiment(self, experimentName, seed):
        settings = self.settings

        if settings['modelType'] != self.modelType:
            raise ValueError('Configuration model type differs')
        
        self.validateName(experimentName)

        # Apply all switches to one training configuration
        self.selectExperiments(experimentName)
        overrides = {}
        if settings['ablation']['enabled']:
            for name, enabled in settings['ablation']['experiments'].items():
                overrides[name] = settings['parameters'].get(name, self.defaults[name]) if enabled else False

        values = self.defaults.copy()
        for source in [settings['parameters'], overrides]:
            if not isinstance(source, dict):
                raise ValueError('Parameters must be a JSON object')
            for name in source:
                if name not in self.defaults:
                    raise ValueError('Unknown configuration field: ' + name)
            values.update(source)

        values['modelType'] = self.modelType
        values['experimentName'] = experimentName
        values['seed'] = seed
        self.values = values
        self.validate()
        self.assignValues()

    def restore(self, values):
        expected = set(self.defaults)
        expected.update(['modelType', 'experimentName', 'seed'])
        if set(values) != expected:
            raise ValueError('Saved configuration fields differ from this model')
        if values['modelType'] != self.modelType:
            raise ValueError('Saved model type differs')
        self.values = values.copy()
        self.validateName(self.values['experimentName'])
        self.validate()
        self.assignValues()

    def validate(self):
        if self.values['device'] not in ['auto', 'cpu', 'cuda']:
            raise ValueError('device must be auto, cpu or cuda')
        if self.values['initialization'] not in ['default', 'xavier']:
            raise ValueError('initialization must be default or xavier')
        # for name in ['batchSize', 'epochs', 'numLayers']:
        for name in ['batchSize', 'epochs']:
            self.validatePositiveInteger(name)
        for name in ['learningRate', 'beta1', 'beta2', 'l2', 'gradientClip', 'dropout']:
            value = self.values[name]
            if type(value) not in [int, float] or not math.isfinite(value):
                raise ValueError(name + ' must be a finite number')
        if self.values['learningRate'] <= 0:
            raise ValueError('learningRate must be positive')
        if self.values['l2'] < 0 or self.values['gradientClip'] < 0:
            raise ValueError('l2 and gradientClip must not be negative')
        for name in ['beta1', 'beta2', 'dropout']:
            if self.values[name] < 0 or self.values[name] >= 1:
                raise ValueError(name + ' must be between 0 and 1, excluding 1')
        self.validateSeed(self.values['seed'])
        for name in ['useTimeOfDay', 'useWeekend', 'useBatchNorm',
                     'useDropout', 'useL2', 'useGradientClip']:
            if type(self.values[name]) is not bool:
                raise ValueError(name + ' must be true or false')
        for name in ['dataDir', 'checkpointDir']:
            value = self.values[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(name + ' must be a nonempty path')

    def validatePositiveInteger(self, name):
        value = self.values[name]
        if type(value) is not int or value <= 0:
            raise ValueError(name + ' must be a positive integer')

    def assignValues(self):
        self.experimentName = self.values['experimentName']
        self.seed = self.values['seed']
        self.dataDir = self.values['dataDir']
        self.checkpointDir = self.values['checkpointDir']
        self.batchSize = self.values['batchSize']
        self.epochs = self.values['epochs']
        self.learningRate = self.values['learningRate']
        self.beta1 = self.values['beta1']
        self.beta2 = self.values['beta2']
        self.device = self.values['device']
        self.useL2 = self.values['useL2']
        self.initialization = self.values['initialization']
        # self.numLayers = self.values['numLayers']
        self.useBatchNorm = self.values['useBatchNorm']
        self.useGradientClip = self.values['useGradientClip']
        self.useDropout = self.values['useDropout']
        self.useTimeOfDay = self.values['useTimeOfDay']
        self.useWeekend = self.values['useWeekend']

        if self.useL2:
            self.l2 = self.values['l2']
        else:
            self.l2 = 0.0

        if self.useGradientClip:
            self.gradientClip = self.values['gradientClip']
        else:
            self.gradientClip = 0.0
        
        if self.useDropout:
            self.dropout = self.values['dropout']
        else:
            self.dropout = 0.0

    # According to the configuration, return the indices of the time features
    def getTimeFeatureIndices(self):
        indices = []
        if self.useTimeOfDay:
            indices.extend([0, 1])
        if self.useWeekend:
            indices.append(2)
        return indices

    def save(self, filePath):
        with open(filePath, 'w', encoding = 'utf-8') as file:
            json.dump(self.values, file, indent = 4, allow_nan = False)

    def validateName(self, name):
        if not isinstance(name, str) or re.fullmatch('[A-Za-z0-9_-]+', name) is None:
            raise ValueError('Names must contain only letters, digits, underscores or hyphens')

    def validateSeed(self, seed):
        if type(seed) is not int or seed < 0 or seed >= 2 ** 32:
            raise ValueError('seed must be an integer between 0 and 4294967295')

    def selectExperiments(self, experimentName = None):
        name = FULL_EXPERIMENT_NAME
        if self.settings['ablation']['enabled']:
            name = ABLATION_EXPERIMENT_NAME

        if experimentName is not None and experimentName != name:
            raise ValueError('Experiment name must match the current configuration: ' + name)
        return [name]

    def validateSettings(self, settings):
        if not isinstance(settings, dict):
            raise ValueError('Configuration must contain a JSON object')
        
        if set(settings) != {'modelType', 'parameters', 'ablation'}:
            raise ValueError('Configuration requires modelType, parameters and ablation')

        parameters = settings['parameters']
        if not isinstance(parameters, dict):
            raise ValueError('Parameters must be a JSON object')
        if 'seed' not in parameters:
            raise ValueError('parameters requires seed')
        self.validateSeed(parameters['seed'])

        ablation = settings['ablation']
        if not isinstance(ablation, dict) or set(ablation) != {'enabled', 'experiments'}:
            raise ValueError('ablation requires enabled and experiments')
        if type(ablation['enabled']) is not bool:
            raise ValueError('ablation.enabled must be true or false')

        experiments = ablation['experiments']
        fields = {'useTimeOfDay', 'useWeekend', 'useDropout',
                  'useL2', 'useGradientClip'}
        if not isinstance(experiments, dict) or set(experiments) != fields:
            raise ValueError('experiments requires useTimeOfDay, useWeekend, '
                             'useDropout, useL2 and useGradientClip')
        for name in fields:
            if type(experiments[name]) is not bool:
                raise ValueError('experiments.' + name + ' must be true or false')

        if settings['modelType'] != self.modelType:
            raise ValueError('Configuration model type differs')

class LSTMConfig(TrainingConfig):

    def __init__(self):
        super().__init__()
        self.modelType = 'lstm'
        self.defaults['hiddenSize'] = 64
        self.defaults['numLayers'] = 1

    def validate(self):
        super().validate()
        # self.validatePositiveInteger('hiddenSize')
        # self.validatePositiveInteger('numLayers')
        for name in ['hiddenSize', 'numLayers']:
            self.validatePositiveInteger(name)


    def assignValues(self):
        super().assignValues()
        self.hiddenSize = self.values['hiddenSize']
        self.numLayers = self.values['numLayers']


class TransformerConfig(TrainingConfig):

    def __init__(self):
        super().__init__()
        self.modelType = 'transformer'
        self.defaults['numLayers'] = 2
        self.defaults['modelSize'] = 64
        self.defaults['numHeads'] = 4
        self.defaults['feedforwardSize'] = 128

    def validate(self):
        super().validate()
        for name in ['modelSize', 'numHeads', 'feedforwardSize']:
            self.validatePositiveInteger(name)
        if self.values['modelSize'] % self.values['numHeads'] != 0:
            raise ValueError('modelSize must be divisible by numHeads')

    def assignValues(self):
        super().assignValues()
        self.modelSize = self.values['modelSize']
        self.numHeads = self.values['numHeads']
        self.feedforwardSize = self.values['feedforwardSize']

