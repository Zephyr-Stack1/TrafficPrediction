#!/usr/bin/env python3

import argparse
import json
from pathlib import Path
from log_config import get_logger


logger = get_logger(__name__)


def resolvePath(projectDir, value):
    filePath = Path(value).expanduser()
    if not filePath.is_absolute():
        filePath = projectDir / filePath
    return filePath.resolve()


def requireFile(filePath):
    if not filePath.is_file():
        raise FileNotFoundError('Required file not found: ' + str(filePath))


def prepare(args, projectDir):
    from data_preparation import (
        MAX_SPEED_CHECK,
        TrafficNpzLoader,
        TrafficCleaner,
        TrafficZScoreNormalizer,
        TrafficTimeFeatureBuilder,
        TrafficDataPreparer,
    )

    dataDir = resolvePath(projectDir, args.dataDir)
    outputDir = resolvePath(projectDir, args.outputDir)
    for split in ['train', 'validation', 'test_features']:
        requireFile(dataDir / (split + '.npz'))

    loader = TrafficNpzLoader(dataDir)
    cleaner = TrafficCleaner(MAX_SPEED_CHECK)
    normalizer = TrafficZScoreNormalizer()
    featureBuilder = TrafficTimeFeatureBuilder()
    preparer = TrafficDataPreparer(loader, cleaner, normalizer, featureBuilder)

    splits = preparer.prepare()
    preparer.saveTrafficData(splits, normalizer, outputDir)
    print('Prepared files saved to: ' + str(outputDir))


def train(args, projectDir):
    configPath = resolvePath(projectDir, args.config)
    requireFile(configPath)
    with open(configPath, 'r', encoding = 'utf-8') as file:
        settings = json.load(file)

    if not isinstance(settings, dict):
        raise ValueError('Configuration must be a JSON object')
    modelType = settings.get('modelType')
    if modelType not in ['lstm', 'transformer']:
        raise ValueError('Unknown model type: ' + str(modelType))

    from training_config import LSTMConfig, TransformerConfig
    from traffic_training import Trainer

    config = LSTMConfig() if modelType == 'lstm' else TransformerConfig()
    config.load(configPath)
    # Command-line output overrides the JSON for this run only
    if args.output is not None:
        outputDir = resolvePath(projectDir, args.output)
        if outputDir.exists() and not outputDir.is_dir():
            raise NotADirectoryError('Output must be a directory: ' + str(outputDir))
        config.settings['parameters']['checkpointDir'] = str(outputDir)
        config.applyExperiment(config.experimentName, config.seed)

    trainer = Trainer(config, projectDir)
    return trainer.run(runName = args.runName)


def predict(args, projectDir):
    checkpointPath = resolvePath(projectDir, args.config)
    dataDir = resolvePath(projectDir, args.dataDir)
    templatePath = resolvePath(projectDir, args.template)
    outputDir = resolvePath(projectDir, args.output)
    if outputDir.exists() and not outputDir.is_dir():
        raise NotADirectoryError('Output must be a directory: ' + str(outputDir))
    outputPath = outputDir / 'submission.csv'

    if outputPath == templatePath:
        raise ValueError('Submission output must differ from the template')
    for filePath in [templatePath, checkpointPath,
                     dataDir / 'test_features.npz', dataDir / 'norm_params.npz']:
        requireFile(filePath)

    from traffic_prediction import TrafficPredictor, SubmissionWriter

    predictor = TrafficPredictor(
        checkpointPath, dataDir, batchSize = args.batchSize, device = args.device
    )
    predictions, sampleIds = predictor.run()
    writer = SubmissionWriter(templatePath)
    writer.build(predictions, sampleIds)
    writer.save(outputPath)
    print('Submission saved: ' + str(outputPath))


def createParser():
    parser = argparse.ArgumentParser(
        prog = 'trafficml',
        description = 'Prepare traffic data, train models and generate submissions.',
        epilog = 'Relative paths are resolved from the project root. Output paths are directories.',
        allow_abbrev = False
    )

    commands = parser.add_subparsers(dest = 'command', required = True)

    prepareParser = commands.add_parser(
        'prepare', help = 'Clean, normalize and prepare data', allow_abbrev = False
    )

    prepareParser.add_argument(
        '-input', '--input', dest = 'dataDir', default = 'data',
        help = 'Raw NPZ directory (default: data)'
    )

    prepareParser.add_argument(
        '-output', '--output', dest = 'outputDir', default = 'processed',
        help = 'Processed data directory (default: processed)'
    )

    prepareParser.set_defaults(handler = prepare)

    trainParser = commands.add_parser(
        'train', help = 'Train using a JSON configuration', allow_abbrev = False
    )

    trainParser.add_argument(
        '-config', '--config', required = True, help = 'Training JSON configuration'
    )

    trainParser.add_argument(
        '-output', '--output', default = None,
        help = 'Checkpoint directory; overrides checkpointDir in the JSON'
    )

    trainParser.add_argument(
        '-runName', '--run-name', dest = 'runName', default = None,
        help = 'Run name (default: timestamp generated by Trainer)'
    )

    trainParser.set_defaults(handler = train)

    predictParser = commands.add_parser(
        'predict', help = 'Load a checkpoint and write submission.csv', allow_abbrev = False
    )

    predictParser.add_argument(
        '-config', '--config', '--checkpoint', dest = 'config', required = True,
        help = 'Trained .pt checkpoint (not a JSON configuration)'
    )

    predictParser.add_argument(
        '-input', '--input', dest = 'dataDir', default = 'processed',
        help = 'Processed test data and normalization directory (default: processed)'
    )

    predictParser.add_argument(
        '-output', '--output', default = 'submission',
        help = 'Directory for submission.csv (default: submission); existing CSV is overwritten'
    )

    predictParser.add_argument(
        '-template', '--template', default = 'data/sample_submission.csv',
        help = 'Official submission template'
    )

    predictParser.add_argument(
        '-batchSize', '--batch-size', dest = 'batchSize', type = int, default = 256
    )

    predictParser.add_argument(
        '-device', '--device', choices = ['auto', 'cpu', 'cuda'], default = 'auto'
    )

    predictParser.set_defaults(handler = predict)
    
    return parser


def main():
    parser = createParser()
    args = parser.parse_args()

    #logger.info('----------Command started: command=%s, output=%s----------',
    #        args.command, args.output)
    logger.info('----------Command started: command=%s, output=%s----------',
            args.command, args.outputDir if args.command == 'prepare' else args.output)

    if args.command == 'predict' and args.batchSize <= 0:
        parser.error('--batch-size must be a positive integer')

    projectDir = Path(__file__).resolve().parent.parent
    args.handler(args, projectDir)

    logger.info('----------Command completed: %s----------', args.command)


if __name__ == '__main__':
    main()
