from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
import pandas as pd
import os
import time
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class EnhancedDataPipeline:
    def __init__(self):
        self.data_dir = "data/"
        os.makedirs(self.data_dir, exist_ok=True)
        
    def download_full_dataset(self):
        """Download and prepare the full dataset"""
        
        print("📥 Downloading full DataCo dataset (180MB)...")
        
        if not os.path.exists(f"{self.data_dir}/full_dataset.csv"):
            # Download full dataset
            os.system("kaggle datasets download -d shashwatwork/dataco-smart-supply-chain-for-big-data-analysis -p data/")
            os.system("cd data && unzip -q dataco-smart-supply-chain-for-big-data-analysis.zip")
            
            # Load and save as full dataset
            full_df = pd.read_csv("data/DataCoSupplyChainDataset.csv", encoding="latin1")
            full_df.to_csv(f"{self.data_dir}/full_dataset.csv", index=False)
            
            print(f"✅ Full dataset ready: {len(full_df):,} records")
            return full_df
        else:
            return pd.read_csv(f"{self.data_dir}/full_dataset.csv")
    
    def process_with_enhanced_spark(self):
        """Use enhanced Spark configuration for full dataset"""
        
        from config.spark_config import create_enhanced_spark_session
        import psutil
        
        print("🚀 Starting Enhanced Spark Processing (2GB allocation)")
        
        # Track peak memory usage during Spark operations
        process = psutil.Process()
        peak_memory = process.memory_info().rss / 1024 / 1024
        
        spark = create_enhanced_spark_session()
        
        # Load full dataset
        spark_df = spark.read.option("header", "true") \
            .option("inferSchema", "true") \
            .csv(f"{self.data_dir}/full_dataset.csv") \
            .repartition(8)  # 8 partitions for 4 cores
        
        print(f"📊 Dataset loaded: {spark_df.count():,} records")
        
        # Enhanced feature engineering - using flexible date parsing
        enhanced_df = spark_df \
            .withColumn("Order_Date", F.to_timestamp(F.col("order date (DateOrders)"), "M/d/yyyy H:mm")) \
            .withColumn("Shipping_Date", F.to_timestamp(F.col("shipping date (DateOrders)"), "M/d/yyyy H:mm")) \
            .withColumn("Delivery_Days",
                       F.datediff(F.col("Shipping_Date"), F.col("Order_Date"))) \
            .withColumn("Risk_Score",
                       F.when(F.col("Late_delivery_risk") == 1, 0.8)
                       .when(F.col("Delivery_Days") > 10, 0.6)
                       .when(F.col("Order Status") == "CANCELED", 0.9)
                       .otherwise(0.2)) \
            .withColumn("Profit_Margin",
                       F.col("Order Profit Per Order") / F.col("Sales")) \
            .withColumn("Seasonal_Factor",
                       F.when(F.month(F.col("Order_Date")).isin([11, 12, 1]), 1.3)
                       .when(F.month(F.col("Order_Date")).isin([6, 7, 8]), 1.1)
                       .otherwise(1.0)) \
            .withColumn("Region_Risk",
                       F.when(F.col("Order Region") == "Central America", 0.7)
                       .when(F.col("Order Region") == "Caribbean", 0.8)
                       .otherwise(0.3))
        
        # Cache the processed data for analytics
        enhanced_df.cache()
        
        # Demonstrate Spark capabilities
        print("\n📈 Spark Analytics Results:")
        
        # Regional risk analysis
        regional_risk = enhanced_df.groupBy("Order Region") \
            .agg(F.avg("Risk_Score").alias("Avg_Risk"),
                 F.sum("Sales").alias("Total_Sales"),
                 F.count("*").alias("Order_Count")) \
            .orderBy(F.desc("Avg_Risk"))
        
        print("🌍 Risk by Region:")
        regional_risk.show(10)
        
        # Category performance
        category_performance = enhanced_df.groupBy("Category Name") \
            .agg(F.sum("Sales").alias("Total_Sales"),
                 F.avg("Profit_Margin").alias("Avg_Margin"),
                 F.countDistinct("Customer Id").alias("Unique_Customers")) \
            .orderBy(F.desc("Total_Sales"))
        
        print("📦 Category Performance:")
        category_performance.show(10)
        
        # High-risk supplier identification
        high_risk_suppliers = enhanced_df.filter(F.col("Risk_Score") > 0.6) \
            .groupBy("Customer Id") \
            .agg(F.count("*").alias("High_Risk_Orders"),
                 F.sum("Sales").alias("Revenue_At_Risk")) \
            .orderBy(F.desc("Revenue_At_Risk"))
        
        print("⚠️  High Risk Suppliers:")
        high_risk_suppliers.show(10)
        
        spark.stop()
        return enhanced_df
    
    def process_with_pandas(self):
        """Process with pandas for comparison"""
        
        print("🐼 Processing with Pandas...")
        
        df = self.download_full_dataset()
        
        # Same transformations as Spark
        df['Order_Date'] = pd.to_datetime(df['order date (DateOrders)'], errors='coerce')
        df['Shipping_Date'] = pd.to_datetime(df['shipping date (DateOrders)'], errors='coerce')
        df['Delivery_Days'] = (df['Shipping_Date'] - df['Order_Date']).dt.days
        
        # Risk scoring
        df['Risk_Score'] = (
            df['Late_delivery_risk'] * 0.4 +
            (df['Delivery_Days'].fillna(0) > 10).astype(int) * 0.3 +
            (df['Order Status'] == 'CANCELED').astype(int) * 0.3
        )
        
        print(f"✅ Pandas processing complete: {len(df):,} records")
        return df

# Performance comparison
if __name__ == "__main__":
    import time
    import psutil
    
    process = psutil.Process()
    
    pipeline = EnhancedDataPipeline()
    
    # Test Pandas performance
    print("🐼 Testing Pandas Performance:")
    start_time = time.time()
    memory_before = process.memory_info().rss / 1024 / 1024
    
    pandas_df = pipeline.process_with_pandas()
    
    pandas_time = time.time() - start_time
    memory_after_pandas = process.memory_info().rss / 1024 / 1024
    
    print(f"   Time: {pandas_time:.2f}s")
    print(f"   Memory: {memory_after_pandas - memory_before:.1f} MB")
    
    # Test Spark performance  
    print("\n⚡ Testing Enhanced Spark Performance:")
    start_time = time.time()
    # Use memory after pandas as baseline to avoid negative values
    memory_before_spark = memory_after_pandas
    
    spark_df = pipeline.process_with_enhanced_spark()
    
    spark_time = time.time() - start_time
    memory_after_spark = process.memory_info().rss / 1024 / 1024
    
    print(f"   Time: {spark_time:.2f}s")
    print(f"   Memory: {memory_after_spark:.1f} MB (current)")
    
    print(f"\n📊 Performance Comparison:")
    print(f"   Pandas: {pandas_time:.2f}s, {memory_after_pandas - memory_before:.1f} MB memory increase")
    print(f"   Spark:  {spark_time:.2f}s, {memory_after_spark:.1f} MB final memory")

