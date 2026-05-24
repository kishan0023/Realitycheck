# database.py
"""
SQLite Database Manager for RealityCheck
Handles articles, verifications, and ingestion logs
NO RAG - removed rag_documents table
"""
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional

class Database:
    """SQLite database manager for RealityCheck"""
    
    def __init__(self, db_path: str = "realitycheck.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.create_tables()
        print(f"✅ Database connected: {db_path}")
    
    # ==========================================
    # TABLE CREATION
    # ==========================================
    def create_tables(self):
        """Create all required tables if they don't exist"""
        cursor = self.conn.cursor()
        
        # Articles table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS articles (
                id VARCHAR(32) PRIMARY KEY,
                title TEXT NOT NULL,
                summary TEXT,
                link TEXT NOT NULL,
                source_name VARCHAR(255),
                source_domain VARCHAR(255),
                published TIMESTAMP,
                fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                word_count INTEGER DEFAULT 0,
                category VARCHAR(20) DEFAULT 'unclassified',
                classification_method VARCHAR(50)
            )
        """)
        
        # Indexes for articles
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_articles_category ON articles(category)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_articles_fetched ON articles(fetched_at)
        """)
        
        # Verifications table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article_id VARCHAR(32) UNIQUE NOT NULL,
                verdict VARCHAR(20) NOT NULL DEFAULT 'UNVERIFIABLE',
                confidence FLOAT DEFAULT 50.0,
                score FLOAT DEFAULT 0.5,
                reasoning TEXT,
                method VARCHAR(50),
                verified_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (article_id) REFERENCES articles(id) ON DELETE CASCADE
            )
        """)
        
        # Ingestion Log table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ingestion_date DATE NOT NULL,
                source VARCHAR(50) NOT NULL DEFAULT 'all_sources',
                articles_fetched INTEGER DEFAULT 0,
                chunks_created INTEGER DEFAULT 0,
                duration_seconds FLOAT DEFAULT 0,
                status VARCHAR(20) DEFAULT 'success',
                error_message TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        self.conn.commit()
        print("✅ Database tables ready")
    
    # ==========================================
    # ARTICLE OPERATIONS
    # ==========================================
    def insert_article(self, article: Dict) -> bool:
        """Insert or replace a single article"""
        try:
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO articles 
                (id, title, summary, link, source_name, source_domain, 
                 published, word_count, category, classification_method)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                str(article.get('id', '')),
                str(article.get('title', 'Untitled')),
                str(article.get('summary', '')),
                str(article.get('link', '#')),
                str(article.get('source_name', 'Unknown')),
                str(article.get('source_domain', article.get('domain', 'unknown'))),
                str(article.get('published', '')),
                int(article.get('word_count', 0)),
                str(article.get('category', 'unclassified')),
                str(article.get('classification_method', 'default'))
            ))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"⚠️ Insert article error: {e}")
            return False
    
    def insert_articles_batch(self, articles: List[Dict]) -> int:
        """Insert multiple articles at once"""
        count = 0
        for article in articles:
            if self.insert_article(article):
                count += 1
        return count
    
    def article_exists(self, article_id: str) -> bool:
        """Check if article already exists"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT 1 FROM articles WHERE id = ?", (str(article_id),))
        return cursor.fetchone() is not None
    
    def get_latest_articles(self, limit: int = 100) -> List[Dict]:
        """Get most recent articles"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM articles 
            ORDER BY fetched_at DESC 
            LIMIT ?
        """, (limit,))
        return [dict(row) for row in cursor.fetchall()]
    
    def get_articles_by_category(self, category: str, limit: int = 50) -> List[Dict]:
        """Get articles filtered by category"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM articles 
            WHERE category = ? 
            ORDER BY fetched_at DESC 
            LIMIT ?
        """, (category, limit))
        return [dict(row) for row in cursor.fetchall()]
    
    def search_articles(self, keyword: str, limit: int = 20) -> List[Dict]:
        """Search articles by keyword in title or summary"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM articles 
            WHERE title LIKE ? OR summary LIKE ?
            ORDER BY fetched_at DESC 
            LIMIT ?
        """, (f'%{keyword}%', f'%{keyword}%', limit))
        return [dict(row) for row in cursor.fetchall()]
    
    # ==========================================
    # VERIFICATION OPERATIONS
    # ==========================================
    def insert_verification(self, verification: Dict) -> bool:
        """Insert or update a verification record"""
        try:
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO verifications 
                (article_id, verdict, confidence, score, reasoning, method)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                str(verification.get('article_id', '')),
                str(verification.get('verdict', 'UNVERIFIABLE')),
                float(verification.get('confidence', 50)),
                float(verification.get('score', 0.5)),
                str(verification.get('reasoning', '')),
                str(verification.get('method', 'unknown'))
            ))
            self.conn.commit()
            return True
        except Exception as e:
            print(f"⚠️ Insert verification error: {e}")
            return False
    
    def get_verification(self, article_id: str) -> Optional[Dict]:
        """Get verification for a specific article"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT * FROM verifications WHERE article_id = ?
        """, (str(article_id),))
        row = cursor.fetchone()
        return dict(row) if row else None
    
    # ==========================================
    # STATISTICS
    # ==========================================
    def get_stats(self) -> Dict:
        """Get article statistics with all categories"""
        cursor = self.conn.cursor()
        
        # Total count
        cursor.execute("SELECT COUNT(*) as total FROM articles")
        total = cursor.fetchone()['total']
        
        # Count by category
        cursor.execute("""
            SELECT category, COUNT(*) as count 
            FROM articles 
            GROUP BY category
        """)
        categories = {row['category']: row['count'] for row in cursor.fetchall()}
        
        # Verification stats
        cursor.execute("SELECT COUNT(*) as total FROM verifications")
        verification_count = cursor.fetchone()['total']
        
        return {
            'total_articles': total,
            'fake_news': categories.get('fake_news', 0),
            'verified_news': categories.get('verified_news', 0),
            'suspicious': categories.get('suspicious', 0),
            'unclassified': categories.get('unclassified', 0),
            'verification_count': verification_count
        }
    
    def get_verification_stats(self) -> Dict:
        """Get verification breakdown statistics"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT verdict, COUNT(*) as count 
            FROM verifications 
            GROUP BY verdict
        """)
        verdicts = {row['verdict']: row['count'] for row in cursor.fetchall()}
        
        cursor.execute("SELECT AVG(confidence) as avg_conf FROM verifications")
        avg_confidence = cursor.fetchone()['avg_conf'] or 0
        
        return {
            'verdict_breakdown': verdicts,
            'average_confidence': round(avg_confidence, 1),
            'total_verifications': sum(verdicts.values())
        }
    
    def get_ingestion_stats(self) -> Dict:
        """Get ingestion statistics"""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT 
                COUNT(*) as total_runs,
                SUM(articles_fetched) as total_articles,
                SUM(chunks_created) as total_chunks
            FROM ingestion_log
        """)
        row = cursor.fetchone()
        
        cursor.execute("""
            SELECT ingestion_date, source, articles_fetched, chunks_created, status
            FROM ingestion_log
            ORDER BY ingestion_date DESC
            LIMIT 10
        """)
        recent = [dict(r) for r in cursor.fetchall()]
        
        return {
            'total_runs': row['total_runs'] or 0,
            'total_articles_fetched': row['total_articles'] or 0,
            'total_chunks_created': row['total_chunks'] or 0,
            'recent_logs': recent
        }
    
    # ==========================================
    # CLEANUP OPERATIONS
    # ==========================================
    def cleanup_old_articles(self, days: int = 90) -> int:
        """Remove articles older than specified days"""
        cursor = self.conn.cursor()
        cursor.execute("""
            DELETE FROM articles 
            WHERE fetched_at < datetime('now', '-' || ? || ' days')
        """, (days,))
        deleted = cursor.rowcount
        self.conn.commit()
        print(f"🗑️ Deleted {deleted} articles older than {days} days")
        return deleted
    
    def vacuum(self):
        """Optimize database by reclaiming unused space"""
        cursor = self.conn.cursor()
        cursor.execute("VACUUM")
        print("✅ Database optimized")
    
    # ==========================================
    # CONNECTION MANAGEMENT
    # ==========================================
    def close(self):
        """Close database connection safely"""
        try:
            if self.conn:
                self.conn.close()
                print("🔒 Database connection closed")
        except Exception as e:
            print(f"⚠️ Error closing database: {e}")
    
    def __del__(self):
        """Destructor to ensure connection is closed"""
        self.close()
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


# ==========================================
# TEST FUNCTION
# ==========================================
def test_database():
    """Test database functionality"""
    print("=" * 60)
    print("🧪 Testing Database Module")
    print("=" * 60)
    
    # Create database
    db = Database("test_realitycheck.db")
    
    # Test article insertion
    test_article = {
        'id': 'test_001',
        'title': 'Test Article Title',
        'summary': 'This is a test article summary',
        'link': 'https://example.com/test',
        'source_name': 'Test Source',
        'source_domain': 'example.com',
        'published': datetime.now().isoformat(),
        'word_count': 50,
        'category': 'verified_news',
        'classification_method': 'domain'
    }
    
    success = db.insert_article(test_article)
    print(f"Insert article: {'✅' if success else '❌'}")
    
    # Test retrieval
    articles = db.get_latest_articles(5)
    print(f"Latest articles: {len(articles)}")
    
    # Test stats
    stats = db.get_stats()
    print(f"Stats: {stats}")
    
    # Test existence check
    exists = db.article_exists('test_001')
    print(f"Article exists: {'✅' if exists else '❌'}")
    
    # Cleanup
    db.close()
    
    # Remove test database
    import os
    if os.path.exists("test_realitycheck.db"):
        os.remove("test_realitycheck.db")
        print("🗑️ Test database removed")
    
    print("✅ Database test completed!")


if __name__ == "__main__":
    test_database()