from pyspark.sql import SparkSession
from pyspark.conf import SparkConf

def create_enhanced_spark_session():
    """
    Enhanced Spark session with 2GB total memory
    - 1GB driver memory + 1GB executor memory  
    - Optimized for 180MB dataset with room to grow
    - 4 cores for better parallel processing
    """
    
    conf = SparkConf() \
        .setAppName("SupplyChain-Enhanced") \
        .setMaster("local[4]") \
        .set("spark.executor.memory", "1g") \
        .set("spark.driver.memory", "1g") \
        .set("spark.driver.maxResultSize", "256m") \
        .set("spark.sql.shuffle.partitions", "8") \
        .set("spark.default.parallelism", "8") \
        .set("spark.sql.adaptive.enabled", "true") \
        .set("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "64MB") \
        .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .set("spark.kryo.unsafe", "true") \
        .set("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .set("spark.sql.adaptive.skewJoin.enabled", "true") \
        .set("spark.sql.adaptive.localShuffleReader.enabled", "true")
    
    spark = SparkSession.builder \
        .config(conf=conf) \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("WARN")
    
    print(f"✅ Enhanced Spark started - Memory: 2GB, Cores: 4")
    print(f"   Driver: 1GB, Executor: 1GB, Partitions: 8")
    
    return spark

# Performance test function
def test_spark_performance():
    """Test enhanced Spark performance"""
    import time
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    memory_before = process.memory_info().rss / 1024 / 1024
    
    spark = create_enhanced_spark_session()
    
    # Create larger test dataset to utilize 2GB
    print("🧪 Creating test dataset...")
    data = [(i, f"product_{i}", f"category_{i%10}", i*10.5, i%2) 
            for i in range(50000)]  # 50K records
    
    columns = ["id", "product", "category", "sales", "risk"]
    
    start_time = time.time()
    
    df = spark.createDataFrame(data, columns) \
        .repartition(8) \
        .cache()  # Cache in memory
    
    # Perform operations that utilize memory
    result = df.groupBy("category") \
        .agg({"sales": "sum", "risk": "avg"}) \
        .orderBy("category") \
        .collect()
    
    processing_time = time.time() - start_time
    memory_after = process.memory_info().rss / 1024 / 1024
    
    print(f"✅ Processed 50K records in {processing_time:.2f}s")
    print(f"📊 Categories processed: {len(result)}")
    print(f"💾 Memory used: {memory_after - memory_before:.1f} MB")
    print(f"⚡ Records/second: {50000/processing_time:.0f}")
    
    spark.stop()
    return processing_time

if __name__ == "__main__":
    test_spark_performance()

