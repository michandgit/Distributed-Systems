"""
Distributed Data Processing System
A parallel data processing pipeline for handling large-scale datasets
with optimized transformation workflows and distributed computing capabilities.
"""

import multiprocessing as mp
from multiprocessing import Pool
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import time
import json
from functools import partial
from typing import List, Dict, Any, Callable
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataChunk:
    """Represents a chunk of data for parallel processing"""
    def __init__(self, data: pd.DataFrame, chunk_id: int):
        self.data = data
        self.chunk_id = chunk_id
        self.size = len(data)


class DistributedProcessor:
    """
    Main class for distributed data processing with parallel execution
    Handles data chunking, parallel transformation, and result aggregation
    """
    
    def __init__(self, num_workers: int = None):
        self.num_workers = num_workers or mp.cpu_count()
        logger.info(f"Initialized processor with {self.num_workers} workers")
    
    def chunk_data(self, data: pd.DataFrame, chunk_size: int = None) -> List[DataChunk]:
        """Split data into chunks for parallel processing"""
        if chunk_size is None:
            chunk_size = max(len(data) // self.num_workers, 1)
        
        chunks = []
        for i, start in enumerate(range(0, len(data), chunk_size)):
            end = min(start + chunk_size, len(data))
            chunk = DataChunk(data.iloc[start:end].copy(), i)
            chunks.append(chunk)
        
        logger.info(f"Data split into {len(chunks)} chunks")
        return chunks
    
    @staticmethod
    def transform_chunk(chunk: DataChunk, transformations: List[Callable]) -> pd.DataFrame:
        """Apply transformations to a single chunk - static method for pickling"""
        result = chunk.data.copy()
        
        for transform in transformations:
            result = transform(result)
        
        logger.info(f"Chunk {chunk.chunk_id} processed: {chunk.size} records")
        return result
    
    def parallel_process(self, data: pd.DataFrame, transformations: List[Callable]) -> pd.DataFrame:
        """Process data in parallel using multiprocessing"""
        start_time = time.time()
        
        # Split data into chunks
        chunks = self.chunk_data(data)
        
        # Create partial function with transformations
        process_func = partial(DistributedProcessor.transform_chunk, transformations=transformations)
        
        # Process chunks in parallel
        with Pool(processes=self.num_workers) as pool:
            results = pool.map(process_func, chunks)
        
        # Combine results
        final_result = pd.concat(results, ignore_index=True)
        
        elapsed_time = time.time() - start_time
        logger.info(f"Parallel processing completed in {elapsed_time:.2f}s")
        
        return final_result
    
    @staticmethod
    def map_worker(chunk_data: pd.DataFrame, map_func: Callable) -> Any:
        """Worker function for map phase"""
        return map_func(chunk_data)
    
    def map_reduce(self, data: pd.DataFrame, map_func: Callable, reduce_func: Callable) -> Any:
        """Implement MapReduce paradigm for distributed processing"""
        start_time = time.time()
        
        chunks = self.chunk_data(data)
        
        # Map phase
        map_partial = partial(DistributedProcessor.map_worker, map_func=map_func)
        with Pool(processes=self.num_workers) as pool:
            mapped_results = pool.map(map_partial, [chunk.data for chunk in chunks])
        
        # Reduce phase
        final_result = reduce_func(mapped_results)
        
        elapsed_time = time.time() - start_time
        logger.info(f"MapReduce completed in {elapsed_time:.2f}s")
        
        return final_result


class DataTransformations:
    """Collection of optimized data transformation functions"""
    
    @staticmethod
    def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """Remove or impute missing values"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        return df
    
    @staticmethod
    def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize numeric columns using vectorized operations"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            col_min = df[col].min()
            col_max = df[col].max()
            if col_max != col_min:
                df[col] = (df[col] - col_min) / (col_max - col_min)
        return df
    
    @staticmethod
    def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
        """Create derived features using optimized numpy operations"""
        if 'value' in df.columns:
            df['value_squared'] = np.square(df['value'])
            df['value_log'] = np.log1p(df['value'].clip(lower=0))
        return df
    
    @staticmethod
    def aggregate_by_category(df: pd.DataFrame) -> pd.DataFrame:
        """Efficient groupby aggregation"""
        if 'category' in df.columns and 'value' in df.columns:
            agg_df = df.groupby('category')['value'].agg(['mean', 'sum', 'count']).reset_index()
            df = df.merge(agg_df, on='category', how='left', suffixes=('', '_agg'))
        return df
    
    @staticmethod
    def filter_outliers(df: pd.DataFrame, column: str = 'value', threshold: float = 3.0) -> pd.DataFrame:
        """Remove outliers using z-score method"""
        if column in df.columns:
            col_mean = df[column].mean()
            col_std = df[column].std()
            if col_std > 0:
                z_scores = np.abs((df[column] - col_mean) / col_std)
                df = df[z_scores < threshold].copy()
        return df


class PerformanceOptimizer:
    """Tools for measuring and optimizing pipeline performance"""
    
    @staticmethod
    def benchmark_processing(num_workers: int, data: pd.DataFrame, 
                           transformations: List[Callable]) -> Dict[str, float]:
        """Compare sequential vs parallel processing performance"""
        
        # Sequential processing
        logger.info("Running sequential benchmark...")
        start_seq = time.time()
        result_seq = data.copy()
        for transform in transformations:
            result_seq = transform(result_seq)
        time_seq = time.time() - start_seq
        
        # Parallel processing
        logger.info("Running parallel benchmark...")
        processor = DistributedProcessor(num_workers=num_workers)
        start_par = time.time()
        result_par = processor.parallel_process(data, transformations)
        time_par = time.time() - start_par
        
        speedup = time_seq / time_par
        improvement = ((time_seq - time_par) / time_seq) * 100
        
        metrics = {
            'sequential_time': time_seq,
            'parallel_time': time_par,
            'speedup': speedup,
            'improvement_percentage': improvement
        }
        
        logger.info(f"Performance improvement: {improvement:.2f}%")
        logger.info(f"Speedup: {speedup:.2f}x")
        
        return metrics


# Example Usage and Demo
def generate_sample_data(n_rows: int = 100000) -> pd.DataFrame:
    """Generate sample dataset for testing"""
    np.random.seed(42)
    data = {
        'id': range(n_rows),
        'category': np.random.choice(['A', 'B', 'C', 'D'], n_rows),
        'value': np.random.randn(n_rows) * 100 + 500,
        'score': np.random.uniform(0, 100, n_rows),
        'timestamp': pd.date_range('2024-01-01', periods=n_rows, freq='1min')
    }
    return pd.DataFrame(data)


def map_function(df: pd.DataFrame) -> Dict[str, float]:
    """Map function for MapReduce: calculate statistics per chunk"""
    return {
        'sum': df['value'].sum(),
        'count': len(df),
        'mean': df['value'].mean(),
        'max': df['value'].max(),
        'min': df['value'].min()
    }


def reduce_function(mapped_results: List[Dict[str, float]]) -> Dict[str, float]:
    """Reduce function: aggregate results from all chunks"""
    total_sum = sum(r['sum'] for r in mapped_results)
    total_count = sum(r['count'] for r in mapped_results)
    
    return {
        'total_sum': total_sum,
        'total_count': total_count,
        'overall_mean': total_sum / total_count,
        'global_max': max(r['max'] for r in mapped_results),
        'global_min': min(r['min'] for r in mapped_results)
    }


def main():
    """Main execution function demonstrating the distributed processing system"""
    
    print("=" * 80)
    print("DISTRIBUTED DATA PROCESSING SYSTEM - DEMO")
    print("=" * 80)
    
    # Generate sample data
    print("\n1. Generating sample dataset (100,000 records)...")
    data = generate_sample_data(100000)
    print(f"   Dataset shape: {data.shape}")
    print(f"   Memory usage: {data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Get number of workers
    num_workers = mp.cpu_count()
    print(f"\n2. Initializing distributed processor with {num_workers} workers...")
    
    # Define transformation pipeline
    print("\n3. Setting up transformation pipeline...")
    transformations = [
        DataTransformations.clean_missing_values,
        DataTransformations.normalize_data,
        DataTransformations.feature_engineering,
        DataTransformations.aggregate_by_category,
    ]
    
    # Run performance benchmark
    print("\n4. Running performance benchmark...")
    print("-" * 80)
    metrics = PerformanceOptimizer.benchmark_processing(num_workers, data, transformations)
    
    print("\n   PERFORMANCE METRICS:")
    print(f"   Sequential Time:  {metrics['sequential_time']:.3f}s")
    print(f"   Parallel Time:    {metrics['parallel_time']:.3f}s")
    print(f"   Speedup:          {metrics['speedup']:.2f}x")
    print(f"   Improvement:      {metrics['improvement_percentage']:.2f}%")
    
    # Demonstrate MapReduce
    print("\n5. Demonstrating MapReduce pattern...")
    processor = DistributedProcessor(num_workers=num_workers)
    mapreduce_result = processor.map_reduce(data, map_function, reduce_function)
    
    print("\n   MAPREDUCE RESULTS:")
    for key, value in mapreduce_result.items():
        print(f"   {key}: {value:.2f}")
    
    print("\n" + "=" * 80)
    print("DEMO COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    # Required for Windows multiprocessing
    mp.freeze_support()
    main()