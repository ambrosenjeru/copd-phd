import logging
import os
from datetime import datetime

def setup_logger(name, log_file=None, level=logging.INFO):
    """Set up a logger with the specified name and log file."""
    
    # Create logs directory if it doesn't exist
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # Generate log file name if not provided
    if log_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
    else:
        log_file = os.path.join(log_dir, log_file)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Set up file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    
    # Set up console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

class PerformanceMonitor:
    """Monitor and log performance metrics for models."""
    
    def __init__(self, logger_name="performance"):
        self.logger = setup_logger(logger_name)
        self.metrics = {}
        
    def log_training_start(self, model_name, dataset_size, hyperparameters=None):
        """Log the start of model training."""
        self.logger.info(f"Started training {model_name}")
        self.logger.info(f"Dataset size: {dataset_size}")
        if hyperparameters:
            self.logger.info(f"Hyperparameters: {hyperparameters}")
    
    def log_training_end(self, model_name, training_time, final_metrics):
        """Log the end of model training."""
        self.logger.info(f"Completed training {model_name}")
        self.logger.info(f"Training time: {training_time:.2f} seconds")
        self.logger.info(f"Final metrics: {final_metrics}")
        
        # Store metrics
        self.metrics[model_name] = {
            'training_time': training_time,
            'metrics': final_metrics,
            'timestamp': datetime.now()
        }
    
    def log_prediction(self, model_name, input_type, prediction, confidence, processing_time):
        """Log a single prediction."""
        self.logger.info(f"Prediction made with {model_name}")
        self.logger.info(f"Input type: {input_type}")
        self.logger.info(f"Prediction: {prediction}")
        self.logger.info(f"Confidence: {confidence:.4f}")
        self.logger.info(f"Processing time: {processing_time:.4f} seconds")
    
    def log_error(self, error_message, context=None):
        """Log an error with context."""
        self.logger.error(f"Error: {error_message}")
        if context:
            self.logger.error(f"Context: {context}")
    
    def log_system_info(self, system_info):
        """Log system information."""
        self.logger.info("System Information:")
        for key, value in system_info.items():
            self.logger.info(f"  {key}: {value}")
    
    def get_performance_summary(self):
        """Get a summary of all recorded performance metrics."""
        return self.metrics
    
    def save_metrics_to_file(self, filepath):
        """Save performance metrics to a file."""
        import json
        
        # Convert datetime objects to strings for JSON serialization
        metrics_json = {}
        for model_name, data in self.metrics.items():
            metrics_json[model_name] = {
                'training_time': data['training_time'],
                'metrics': data['metrics'],
                'timestamp': data['timestamp'].isoformat()
            }
        
        with open(filepath, 'w') as f:
            json.dump(metrics_json, f, indent=2)
        
        self.logger.info(f"Performance metrics saved to {filepath}")