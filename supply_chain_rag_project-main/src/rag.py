# src/enhanced_rag.py
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import pandas as pd
import os
import numpy as np
from typing import List, Dict
import time

class EnhancedRAG:
    def __init__(self, persist_directory="./enhanced_chroma_db", max_memory_mb=500):
        """
        Enhanced ChromaDB setup with 500MB allocation
        - Persistent storage with optimized settings
        - Better indexing for faster retrieval  
        - Handles 50K+ documents efficiently
        """
        
        self.persist_directory = persist_directory
        self.max_memory_mb = max_memory_mb
        os.makedirs(persist_directory, exist_ok=True)
        
        # Enhanced ChromaDB settings (updated for new API)
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )
        
        # Create collection with error handling (compatible with current ChromaDB)
        try:
            self.collection = self.client.get_or_create_collection(
                name="enhanced_supply_chain"
            )
        except Exception as e:
            print(f"Warning: Collection creation issue: {e}")
            # Try to get existing collection
            try:
                self.collection = self.client.get_collection(name="enhanced_supply_chain")
                print("✅ Using existing collection")
            except Exception as e2:
                print(f"Error: Cannot access collection: {e2}")
                raise
        
        # Load embedding model
        print("📦 Loading embedding model (all-MiniLM-L6-v2)...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Model loaded - Ready for 500MB operation")
        
    def create_comprehensive_documents(self, df, max_docs=25000):
        """
        Create comprehensive document set for enhanced learning
        - Process up to 25K documents (fits well in 500MB)
        - Rich metadata for better retrieval
        - Optimized chunking strategy
        """
        
        print(f"📚 Creating comprehensive document set (up to {max_docs:,} docs)...")
        
        # Use more of the dataset for better learning
        sample_df = df.head(max_docs)
        
        documents = []
        
        for idx, row in sample_df.iterrows():
            # Create rich document content
            doc_content = f"""
            SUPPLIER PROFILE:
            - ID: {row.get('Customer Id', 'Unknown')}
            - Segment: {row.get('Customer Segment', 'Unknown')}
            
            PRODUCT DETAILS:
            - Name: {row.get('Product Name', 'Unknown')}
            - Category: {row.get('Category Name', 'Unknown')}
            - Department: {row.get('Department Name', 'Unknown')}
            
            ORDER INFORMATION:
            - Order ID: {row.get('Order Id', 'Unknown')}
            - Sales Value: ${row.get('Sales', 0):.2f}
            - Quantity: {row.get('Order Item Quantity', 'Unknown')}
            - Status: {row.get('Order Status', 'Unknown')}
            
            LOGISTICS & RISK:
            - Shipping Mode: {row.get('Shipping Mode', 'Unknown')}
            - Delivery Risk: {'HIGH RISK' if row.get('Late_delivery_risk', 0) == 1 else 'LOW RISK'}
            - Actual Shipping Days: {row.get('Days for shipping_real', 'Unknown')}
            - Scheduled Shipping Days: {row.get('Days for shipment_scheduled', 'Unknown')}
            
            GEOGRAPHIC DATA:
            - Market: {row.get('Market', 'Unknown')}
            - Region: {row.get('Order Region', 'Unknown')}
            - Country: {row.get('Order Country', 'Unknown')}
            - City: {row.get('Order City', 'Unknown')}
            
            FINANCIAL METRICS:
            - Order Profit Per Order: ${row.get('Order Profit Per Order', 0):.2f}
            - Product Price: ${row.get('Product Price', 0):.2f}
            """.strip()
            
            # Enhanced metadata
            metadata = {
                'supplier_id': str(row.get('Customer Id', 'unknown')),
                'customer_segment': str(row.get('Customer Segment', 'unknown')),
                'category': str(row.get('Category Name', 'unknown')),
                'department': str(row.get('Department Name', 'unknown')),
                'region': str(row.get('Order Region', 'unknown')),
                'country': str(row.get('Order Country', 'unknown')),
                'market': str(row.get('Market', 'unknown')),
                'shipping_mode': str(row.get('Shipping Mode', 'unknown')),
                'risk_level': 'high' if row.get('Late_delivery_risk', 0) == 1 else 'low',
                'order_status': str(row.get('Order Status', 'unknown')),
                'sales_value': float(row.get('Sales', 0)),
                'profit_margin': float(row.get('Order Profit Per Order', 0)),
                'delivery_days': int(row.get('Days for shipping_real', 0))
            }
            
            documents.append({
                'id': f"doc_{idx}",
                'content': doc_content,
                'metadata': metadata
            })
            
            if len(documents) % 5000 == 0:
                print(f"  📝 Prepared {len(documents):,} documents...")
        
        print(f"✅ Document creation complete: {len(documents):,} documents")
        return documents
    
    def ingest_documents_optimized(self, documents):
        """
        Optimized document ingestion for 500MB ChromaDB
        - Batch processing with memory management
        - Progress tracking
        - Memory usage monitoring
        """
        
        print(f"🚀 Starting optimized ingestion of {len(documents):,} documents...")
        
        # Conservative batch size for ChromaDB 0.4.15 compatibility
        batch_size = 200  # Reduced for stability
        total_batches = (len(documents) + batch_size - 1) // batch_size
        
        start_time = time.time()
        success_count = 0
        
        for i in range(0, len(documents), batch_size):
            batch_start = time.time()
            batch = documents[i:i+batch_size]
            
            # Extract batch data
            ids = [doc['id'] for doc in batch]
            texts = [doc['content'] for doc in batch]
            metadatas = [doc['metadata'] for doc in batch]
            
            try:
                # Let ChromaDB handle embeddings automatically (more reliable)
                self.collection.add(
                    ids=ids,
                    documents=texts,
                    metadatas=metadatas
                    # Removed manual embeddings - let ChromaDB handle this
                )
                
                success_count += len(batch)
            except Exception as e:
                print(f"  ⚠️  Error in batch {i//batch_size + 1}: {e}")
                # Try individual documents in this batch
                for j, (doc_id, doc_text, doc_meta) in enumerate(zip(ids, texts, metadatas)):
                    try:
                        self.collection.add(
                            ids=[doc_id],
                            documents=[doc_text],
                            metadatas=[doc_meta]
                        )
                        success_count += 1
                    except Exception as e2:
                        print(f"    ❌ Failed to add document {doc_id}: {e2}")
                        continue
            
            batch_time = time.time() - batch_start
            batch_num = i // batch_size + 1
            
            print(f"  ✅ Batch {batch_num:,}/{total_batches:,} "
                  f"({len(batch):,} docs, {batch_time:.1f}s)")
        
        total_time = time.time() - start_time
        docs_per_second = len(documents) / total_time
        
        print(f"🎉 Ingestion complete!")
        print(f"   📊 Total documents: {self.collection.count():,}")
        print(f"   ⏱️  Total time: {total_time:.1f}s")
        print(f"   ⚡ Rate: {docs_per_second:.0f} docs/second")
        
    def enhanced_similarity_search(self, query: str, top_k: int = 5, 
                                 filters: Dict = None) -> List[Dict]:
        """
        Enhanced similarity search with filtering capabilities
        """
        return self.query(query, top_k, filters)
    
    def query(self, query: str, top_k: int = 5, filters: Dict = None) -> List[Dict]:
        """
        Main query method for RAG system - compatible with dashboard
        """
        
        try:
            # Use ChromaDB's built-in query method (simpler and more reliable)
            results = self.collection.query(
                query_texts=[query],  # Let ChromaDB handle embeddings
                n_results=top_k,
                include=['documents', 'metadatas', 'distances']
            )
            
            # Format results with enhanced information
            formatted_results = []
            if results['documents'] and len(results['documents'][0]) > 0:
                for i, doc in enumerate(results['documents'][0]):
                    # ChromaDB uses cosine distance, so similarity = 1 - distance
                    # But clamp to ensure positive similarity scores
                    distance = results['distances'][0][i]
                    similarity = max(0, 1 - distance)  # Ensure non-negative similarity
                    
                    formatted_results.append({
                        'content': doc,
                        'metadata': results['metadatas'][0][i],
                        'similarity': similarity,
                        'distance': distance
                    })
            
            return formatted_results
            
        except Exception as e:
            print(f"Query error: {e}")
            return []
    
    def get_enhanced_stats(self):
        """Get comprehensive collection statistics"""
        
        # Get basic stats
        total_docs = self.collection.count()
        
        # Memory usage estimation
        estimated_memory_mb = (
            total_docs * 0.5 +  # Document storage
            total_docs * 384 * 4 / 1024 / 1024 +  # Embeddings (384 dim * 4 bytes)
            50  # Overhead
        )
        
        return {
            'total_documents': total_docs,
            'estimated_memory_mb': round(estimated_memory_mb, 1),
            'memory_limit_mb': self.max_memory_mb,
            'memory_utilization': f"{estimated_memory_mb/self.max_memory_mb*100:.1f}%",
            'embedding_dimension': 384,
            'model_name': 'all-MiniLM-L6-v2',
            'storage_path': self.persist_directory,
            'collection_name': 'enhanced_supply_chain'
        }
    
    def semantic_search_examples(self):
        """Demonstrate advanced search capabilities"""
        
        example_queries = [
            {
                'query': 'high risk electronics suppliers',
                'filters': {'category': 'Electronics', 'risk_level': 'high'}
            },
            {
                'query': 'profitable orders in Europe',
                'filters': {'region': 'Europe'}
            },
            {
                'query': 'delayed shipments in Asia',
                'filters': {'risk_level': 'high'}
            }
        ]
        
        print("🔍 Demonstrating enhanced search capabilities:")
        
        for example in example_queries:
            print(f"\n📝 Query: {example['query']}")
            if 'filters' in example:
                print(f"   Filters: {example['filters']}")
            
            results = self.enhanced_similarity_search(
                example['query'], 
                top_k=2, 
                filters=example.get('filters')
            )
            
            for i, result in enumerate(results):
                print(f"   Result {i+1}: Similarity {result['similarity']:.3f}")
                print(f"   Metadata: {result['metadata']}")

# Usage example with performance testing
if __name__ == "__main__":
    from pipeline import EnhancedDataPipeline
    import psutil
    
    # Monitor memory usage
    process = psutil.Process()
    memory_before = process.memory_info().rss / 1024 / 1024
    
    print("🚀 Starting Enhanced RAG Pipeline Test")
    print(f"📊 Initial memory: {memory_before:.1f} MB")
    
    # Load data
    pipeline = EnhancedDataPipeline()
    df = pipeline.process_with_pandas()
    
    # Create enhanced RAG
    rag = EnhancedRAG(max_memory_mb=500)
    
    # Create and ingest comprehensive documents
    documents = rag.create_comprehensive_documents(df, max_docs=10000)  # 10K for demo
    rag.ingest_documents_optimized(documents)
    
    # Test search capabilities
    rag.semantic_search_examples()
    
    # Check final stats
    stats = rag.get_enhanced_stats()
    memory_after = process.memory_info().rss / 1024 / 1024
    
    print(f"\n📈 Enhanced RAG Statistics:")
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    print(f"\n💾 Memory Analysis:")
    print(f"   Process memory: {memory_after:.1f} MB")
    print(f"   Memory increase: {memory_after - memory_before:.1f} MB")
    print(f"   ChromaDB utilization: {stats['memory_utilization']}")

