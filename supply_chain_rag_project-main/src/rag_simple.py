# src/rag_simple.py
import chromadb
from sentence_transformers import SentenceTransformer
import pandas as pd
import os
import numpy as np
from typing import List, Dict
import time

class SimpleRAG:
    def __init__(self, persist_directory="./simple_chroma_db", max_memory_mb=500):
        """
        Simple ChromaDB setup that works with current version
        - Basic persistent storage
        - Handles document storage and retrieval
        """
        
        self.persist_directory = persist_directory
        self.max_memory_mb = max_memory_mb
        
        # Clean start - remove existing if there are issues
        if os.path.exists(persist_directory):
            import shutil
            shutil.rmtree(persist_directory)
        
        os.makedirs(persist_directory, exist_ok=True)
        
        # Simple ChromaDB client
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Create a simple collection
        try:
            self.collection = self.client.create_collection(name="supply_chain_data")
        except Exception as e:
            print(f"Collection exists, getting existing: {e}")
            self.collection = self.client.get_collection(name="supply_chain_data")
        
        # Load embedding model
        print("📦 Loading embedding model (all-MiniLM-L6-v2)...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Model loaded - Ready for operation")
        
    def create_simple_documents(self, df, max_docs=5000):
        """
        Create simple document set for testing
        """
        
        print(f"📚 Creating simple document set (up to {max_docs:,} docs)...")
        
        # Use smaller sample for testing
        sample_df = df.head(max_docs)
        
        documents = []
        
        for idx, row in sample_df.iterrows():
            # Create simple document content
            doc_content = f"""
            Supplier: {row.get('Customer Id', 'Unknown')}
            Product: {row.get('Product Name', 'Unknown')}
            Category: {row.get('Category Name', 'Unknown')}
            Sales: ${row.get('Sales', 0):.2f}
            Region: {row.get('Order Region', 'Unknown')}
            Risk: {'HIGH' if row.get('Late_delivery_risk', 0) == 1 else 'LOW'}
            """.strip()
            
            # Simple metadata
            metadata = {
                'supplier_id': str(row.get('Customer Id', 'unknown')),
                'category': str(row.get('Category Name', 'unknown')),
                'region': str(row.get('Order Region', 'unknown')),
                'risk_level': 'high' if row.get('Late_delivery_risk', 0) == 1 else 'low',
                'sales_value': float(row.get('Sales', 0))
            }
            
            documents.append({
                'id': f"doc_{idx}",
                'content': doc_content,
                'metadata': metadata
            })
            
            if len(documents) % 1000 == 0:
                print(f"  📝 Prepared {len(documents):,} documents...")
        
        print(f"✅ Document creation complete: {len(documents):,} documents")
        return documents
    
    def ingest_documents_simple(self, documents):
        """
        Simple document ingestion
        """
        
        print(f"🚀 Starting simple ingestion of {len(documents):,} documents...")
        
        # Smaller batches to avoid issues
        batch_size = 100
        total_batches = (len(documents) + batch_size - 1) // batch_size
        
        start_time = time.time()
        
        for i in range(0, len(documents), batch_size):
            batch_start = time.time()
            batch = documents[i:i+batch_size]
            
            # Extract batch data
            ids = [doc['id'] for doc in batch]
            texts = [doc['content'] for doc in batch]
            metadatas = [doc['metadata'] for doc in batch]
            
            try:
                # Add to ChromaDB (let ChromaDB handle embeddings)
                self.collection.add(
                    ids=ids,
                    documents=texts,
                    metadatas=metadatas
                )
                
                batch_time = time.time() - batch_start
                batch_num = i // batch_size + 1
                
                print(f"  ✅ Batch {batch_num:,}/{total_batches:,} "
                      f"({len(batch):,} docs, {batch_time:.1f}s)")
                      
            except Exception as e:
                print(f"  ❌ Error in batch {batch_num}: {e}")
                continue
        
        total_time = time.time() - start_time
        docs_per_second = len(documents) / total_time if total_time > 0 else 0
        
        print(f"🎉 Ingestion complete!")
        print(f"   📊 Total documents: {self.collection.count():,}")
        print(f"   ⏱️  Total time: {total_time:.1f}s")
        print(f"   ⚡ Rate: {docs_per_second:.0f} docs/second")
        
    def simple_search(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Simple similarity search
        """
        
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                include=['documents', 'metadatas', 'distances']
            )
            
            # Format results
            formatted_results = []
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    'content': doc,
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })
            
            return formatted_results
            
        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def test_search(self):
        """Test search functionality"""
        
        test_queries = [
            "high risk suppliers",
            "electronics products",
            "orders from Europe"
        ]
        
        print("🔍 Testing search functionality:")
        
        for query in test_queries:
            print(f"\n📝 Query: {query}")
            
            results = self.simple_search(query, top_k=2)
            
            for i, result in enumerate(results):
                print(f"   Result {i+1}: Distance {result['distance']:.3f}")
                print(f"   Metadata: {result['metadata']}")

# Usage example
if __name__ == "__main__":
    from pipeline import EnhancedDataPipeline
    import psutil
    
    # Monitor memory usage
    process = psutil.Process()
    memory_before = process.memory_info().rss / 1024 / 1024
    
    print("🚀 Starting Simple RAG Pipeline Test")
    print(f"📊 Initial memory: {memory_before:.1f} MB")
    
    try:
        # Load data
        pipeline = EnhancedDataPipeline()
        df = pipeline.process_with_pandas()
        
        # Create simple RAG
        rag = SimpleRAG(max_memory_mb=500)
        
        # Create and ingest documents
        documents = rag.create_simple_documents(df, max_docs=2000)  # Small test
        rag.ingest_documents_simple(documents)
        
        # Test search capabilities
        rag.test_search()
        
        # Check final stats
        memory_after = process.memory_info().rss / 1024 / 1024
        
        print(f"\n💾 Memory Analysis:")
        print(f"   Process memory: {memory_after:.1f} MB")
        print(f"   Memory increase: {memory_after - memory_before:.1f} MB")
        print("✅ Simple RAG test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during RAG test: {e}")
        import traceback
        traceback.print_exc()
