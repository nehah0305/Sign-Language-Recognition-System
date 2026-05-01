"""
Main Execution Script
Easy-to-use interface for training and prediction
"""

import argparse
import sys
import logging
from pathlib import Path
from config import *
from train import TrainingPipeline
from evaluate import ModelEvaluator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_all_models():
    """Train all models with default configuration"""
    logger.info("="*70)
    logger.info("SIGN LANGUAGE RECOGNITION - COMPLETE TRAINING PIPELINE")
    logger.info("="*70)
    
    try:
        # Initialize pipeline
        pipeline = TrainingPipeline(
            data_dir=DATASET_CONFIG['data_dir'],
            output_dir=TRAINING_CONFIG['output_dir'],
            img_size=DATASET_CONFIG['img_size']
        )
        
        # Load dataset
        logger.info("\n[STEP 1/5] Loading Dataset...")
        if DATASET_CONFIG['use_synthetic_data']:
            pipeline.load_data(use_synthetic=True)
        else:
            pipeline.load_data(
                use_synthetic=False,
                train_dir=DATASET_CONFIG['train_dir'],
                test_dir=DATASET_CONFIG['test_dir']
            )
        
        # Preprocess
        logger.info("\n[STEP 2/5] Preprocessing Images...")
        pipeline.preprocess_for_cnn(
            apply_augmentation=PREPROCESSING_CONFIG['apply_augmentation']
        )
        pipeline.extract_features(
            feature_type=FEATURE_EXTRACTION_CONFIG['feature_type']
        )
        
        # Train models
        logger.info("\n[STEP 3/5] Training Models...")
        
        if TRAINING_CONFIG['train_cnn']:
            logger.info("\n--- Training CNN ---")
            pipeline.train_cnn(
                model_type=CNN_CONFIG['model_type'],
                epochs=CNN_CONFIG['epochs'],
                batch_size=CNN_CONFIG['batch_size']
            )
        
        if TRAINING_CONFIG['train_transfer_learning_cnn']:
            logger.info("\n--- Training Transfer Learning CNN (MobileNetV2) ---")
            pipeline.train_transfer_learning_cnn(
                epochs=TRANSFER_LEARNING_CONFIG['epochs'],
                batch_size=TRANSFER_LEARNING_CONFIG['batch_size'],
                freeze_backbone=TRANSFER_LEARNING_CONFIG['freeze_backbone']
            )
        
        if TRAINING_CONFIG['train_rf']:
            logger.info("\n--- Training Random Forest ---")
            pipeline.train_random_forest(
                n_estimators=RF_CONFIG['n_estimators'],
                max_depth=RF_CONFIG['max_depth'],
                feature_type=FEATURE_EXTRACTION_CONFIG['feature_type']
            )
        
        if TRAINING_CONFIG['train_svm']:
            logger.info("\n--- Training SVM ---")
            pipeline.train_svm(
                kernel=SVM_CONFIG['kernel'],
                C=SVM_CONFIG['C'],
                feature_type=FEATURE_EXTRACTION_CONFIG['feature_type']
            )
        
        if TRAINING_CONFIG['train_knn']:
            logger.info("\n--- Training KNN ---")
            pipeline.train_knn(
                n_neighbors=KNN_CONFIG['n_neighbors'],
                feature_type=FEATURE_EXTRACTION_CONFIG['feature_type']
            )
        
        # Evaluate and visualize
        logger.info("\n[STEP 4/5] Evaluating Models...")
        evaluator = ModelEvaluator(
            output_dir=EVALUATION_CONFIG['output_dir'],
            class_names=pipeline.class_names
        )
        
        results = pipeline.get_results_summary()

        # Compute full classification metrics from stored predictions.
        # This fills precision/recall/F1 values used in report and metrics plots.
        for model_name, metrics in results.items():
            y_pred = metrics.get('predictions')
            if y_pred is None:
                continue

            evaluated = evaluator.evaluate_model(
                pipeline.y_test,
                y_pred,
                model_name=model_name
            )
            results[model_name].update(evaluated)

            if EVALUATION_CONFIG['plot_confusion_matrix']:
                evaluator.plot_confusion_matrix(pipeline.y_test, y_pred, model_name)

            if EVALUATION_CONFIG['plot_metrics_comparison']:
                evaluator.plot_per_class_metrics(pipeline.y_test, y_pred, model_name)
        
        # Plot comparisons
        logger.info("\n[STEP 5/5] Generating Visualizations...")
        
        if EVALUATION_CONFIG['plot_accuracy_comparison']:
            model_accuracies = {
                name: metrics.get('accuracy', 0)
                for name, metrics in results.items()
            }
            evaluator.plot_accuracy_comparison(model_accuracies)
        
        if EVALUATION_CONFIG['plot_training_time']:
            training_times = {
                name: metrics.get('training_time', 0)
                for name, metrics in results.items()
            }
            evaluator.plot_training_time_comparison(training_times)

        if EVALUATION_CONFIG['plot_metrics_comparison']:
            evaluator.plot_metrics_comparison(results)
        
        # Generate report
        evaluator.generate_report(results, training_times)
        
        logger.info("\n" + "="*70)
        logger.info("✅ TRAINING COMPLETE!")
        logger.info("="*70)
        logger.info(f"Models saved to: {TRAINING_CONFIG['output_dir']}/")
        logger.info(f"Visualizations saved to: {EVALUATION_CONFIG['output_dir']}/")
        logger.info("\nNext steps:")
        logger.info("1. Review visualizations in outputs/")
        logger.info("2. Run real-time prediction: python realtime.py")
        logger.info("3. Launch web interface: streamlit run app.py")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}", exc_info=True)
        return False


def run_realtime():
    """Run real-time prediction"""
    logger.info("Starting real-time prediction...")
    try:
        from realtime import PredictionApp
        app = PredictionApp(
            models_dir=TRAINING_CONFIG['output_dir'],
            img_size=DATASET_CONFIG['img_size']
        )
        app.run_interactive()
    except Exception as e:
        logger.error(f"Error running real-time prediction: {e}", exc_info=True)


def run_streamlit():
    """Run Streamlit web interface"""
    logger.info("Launching Streamlit web interface...")
    logger.info("Opening browser at http://localhost:8501")
    import subprocess
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])


def show_info():
    """Show system information"""
    logger.info("="*70)
    logger.info("SIGN LANGUAGE RECOGNITION SYSTEM - CONFIGURATION")
    logger.info("="*70)
    
    logger.info("\n📊 Dataset Configuration:")
    for key, value in DATASET_CONFIG.items():
        logger.info(f"  {key}: {value}")
    
    logger.info("\n🧠 CNN Configuration:")
    for key, value in CNN_CONFIG.items():
        logger.info(f"  {key}: {value}")
    
    logger.info("\n🌳 Random Forest Configuration:")
    for key, value in RF_CONFIG.items():
        logger.info(f"  {key}: {value}")
    
    logger.info("\n📈 SVM Configuration:")
    for key, value in SVM_CONFIG.items():
        logger.info(f"  {key}: {value}")
    
    logger.info("\n🎯 KNN Configuration:")
    for key, value in KNN_CONFIG.items():
        logger.info(f"  {key}: {value}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Sign Language Recognition System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train              # Train all models
  python main.py realtime           # Run real-time prediction
  python main.py streamlit          # Launch web interface
  python main.py info               # Show configuration
        """
    )
    
    parser.add_argument(
        'command',
        choices=['train', 'realtime', 'streamlit', 'info'],
        help='Command to execute'
    )
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_all_models()
    elif args.command == 'realtime':
        run_realtime()
    elif args.command == 'streamlit':
        run_streamlit()
    elif args.command == 'info':
        show_info()


if __name__ == "__main__":
    main()
