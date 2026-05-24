"""
Meta Classifier for Fake News Detection
Ensemble learning system that combines multiple component outputs
NO RAG VERSION - Removed RAG components
"""

import numpy as np
import json
import pickle
import os
from typing import Dict, List, Any, Tuple
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

class MetaClassifier:
    """
    Meta-classifier that learns optimal combination of component outputs
    Uses ensemble of ML models to combine:
    - ML model predictions
    - Groq AI analysis
    - Text heuristics
    """
    
    def __init__(self, model_path: str = "models/meta_classifier.pkl"):
        self.model_path = model_path
        self.models = {}
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_names = []
        
        # Initialize with rule-based fallback (no RAG)
        self.rule_based_weights = {
            'ml': 0.40,
            'groq': 0.40,
            'heuristics': 0.20
        }
        
        # Try to load trained model
        self.load_model()
    
    def extract_features(self, module_outputs: Dict[str, Any]) -> np.ndarray:
        """
        Extract features from module outputs for meta-classifier
        (No RAG features)
        """
        features = []
        
        # ML model features
        ml_data = module_outputs.get('ml', {})
        ml_verdict = ml_data.get('verdict', 'UNKNOWN')
        ml_confidence = ml_data.get('confidence', 0.5)
        ml_score = ml_data.get('score', 0.5)
        
        # Encode ML verdict
        ml_verdict_encoded = {
            'TRUE': 1.0,
            'FALSE': 0.0,
            'MIXED': 0.5,
            'UNKNOWN': 0.5,
            'UNVERIFIABLE': 0.5
        }.get(ml_verdict.upper(), 0.5)
        
        features.extend([
            ml_verdict_encoded,
            float(ml_confidence),
            float(ml_score)
        ])
        
        # Groq AI features
        groq_data = module_outputs.get('groq', {})
        groq_verdict = groq_data.get('verdict', 'UNVERIFIABLE')
        groq_confidence = groq_data.get('confidence', 0.5)
        groq_consistency = groq_data.get('consistency_score', 0.8)
        
        # Encode Groq verdict
        groq_mapping = {
            'LIKELY TRUE': 1.0,
            'PROBABLY TRUE': 0.75,
            'TRUE': 1.0,
            'UNVERIFIED': 0.5,
            'SUSPICIOUS': 0.4,
            'PROBABLY FALSE': 0.25,
            'LIKELY FALSE': 0.0,
            'FALSE': 0.0,
            'MIXED': 0.5,
            'UNVERIFIABLE': 0.5
        }
        
        groq_verdict_score = groq_mapping.get(groq_verdict.upper(), 0.5)
        
        # Check if chain-of-thought was used
        groq_method = str(groq_data.get('method', '')).lower()
        cot_used = 1.0 if 'chain' in groq_method or 'thought' in groq_method else 0.0
        
        features.extend([
            groq_verdict_score,
            float(groq_confidence),
            float(groq_consistency),
            cot_used
        ])
        
        # Heuristics features
        heuristics_data = module_outputs.get('heuristics', {})
        is_suspicious = 1.0 if heuristics_data.get('is_suspicious', False) else 0.0
        suspicion_score = heuristics_data.get('suspicion_score', 0.5)
        clickbait_score = heuristics_data.get('clickbait_score', 0.5)
        sensational_score = heuristics_data.get('sensational_score', 0.5)
        
        features.extend([
            is_suspicious,
            float(suspicion_score),
            float(clickbait_score),
            float(sensational_score)
        ])
        
        # Text statistics (if available)
        metadata = module_outputs.get('metadata', {})
        title = metadata.get('title', '')
        word_count = len(str(title).split())
        exclamation_count = str(title).count('!')
        
        features.extend([
            min(word_count / 100, 1.0),  # Normalize
            min(exclamation_count / 5, 1.0)  # Normalize
        ])
        
        # Add interaction features
        features.append(ml_confidence * groq_confidence)  # Confidence agreement
        features.append(abs(ml_verdict_encoded - groq_verdict_score))  # Verdict disagreement
        features.append(is_suspicious * suspicion_score)  # Suspicion strength
        
        self.feature_names = [
            'ml_verdict', 'ml_confidence', 'ml_score',
            'groq_verdict', 'groq_confidence', 'groq_consistency', 'cot_used',
            'is_suspicious', 'suspicion_score', 'clickbait_score', 'sensational_score',
            'title_length', 'exclamation_density',
            'confidence_agreement', 'verdict_disagreement', 'suspicion_strength'
        ]
        
        return np.array(features).reshape(1, -1)
    
    def _calculate_source_credibility(self, sources: List[str]) -> float:
        """Calculate average credibility of sources (kept for compatibility, but RAG not used)"""
        if not sources:
            return 0.5
        
        credibility_scores = []
        source_credibility_map = {
            'reuters.com': 0.95, 'apnews.com': 0.95, 'bbc.com': 0.90,
            'thehindu.com': 0.85, 'ndtv.com': 0.82, 'news18.com': 0.80,
            'altnews.in': 0.78, 'boomlive.in': 0.77, 'factly.in': 0.76,
            'vishvasnews.com': 0.75
        }
        
        for source in sources:
            source_lower = str(source).lower()
            score = 0.5  # Default
            
            for domain, cred in source_credibility_map.items():
                if domain in source_lower:
                    score = cred
                    break
            
            credibility_scores.append(score)
        
        return np.mean(credibility_scores) if credibility_scores else 0.5
    
    def predict(self, module_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict final verdict using meta-classifier
        """
        # Extract features
        features = self.extract_features(module_outputs)
        
        if self.is_trained and hasattr(self, 'scaler') and self.scaler is not None:
            try:
                # Scale features
                features_scaled = self.scaler.transform(features)
                
                # Get predictions from all models
                predictions = []
                probabilities = []
                
                for model_name, model in self.models.items():
                    if hasattr(model, 'predict_proba'):
                        proba = model.predict_proba(features_scaled)[0]
                        probabilities.append(proba)
                        
                        # Convert to verdict
                        if proba.shape[0] == 2:  # Binary classification
                            # Assuming index 1 is TRUE/REAL
                            verdict_score = proba[1]
                            predictions.append(verdict_score)
                        else:
                            # Multi-class
                            predicted_class = np.argmax(proba)
                            predictions.append(predicted_class / (len(proba) - 1))
                    else:
                        pred = model.predict(features_scaled)[0]
                        predictions.append(float(pred))
                
                # Ensemble predictions (average)
                if predictions:
                    ensemble_prediction = np.mean(predictions)
                    ensemble_confidence = 1.0 - np.std(predictions)  # Higher if models agree
                    
                    # Determine verdict
                    if ensemble_prediction >= 0.7:
                        verdict = "TRUE"
                        confidence = min(95, ensemble_prediction * 100 * ensemble_confidence)
                    elif ensemble_prediction <= 0.3:
                        verdict = "FALSE"
                        confidence = min(95, (1 - ensemble_prediction) * 100 * ensemble_confidence)
                    else:
                        verdict = "MIXED" if 0.4 <= ensemble_prediction <= 0.6 else "UNVERIFIABLE"
                        confidence = 100 - abs(ensemble_prediction - 0.5) * 200 * ensemble_confidence
                    
                    return {
                        "verdict": verdict,
                        "confidence": confidence,
                        "score": ensemble_prediction,
                        "method": "trained_meta_classifier",
                        "probabilities": {
                            "true_prob": ensemble_prediction,
                            "false_prob": 1 - ensemble_prediction,
                            "model_agreement": ensemble_confidence
                        },
                        "feature_count": len(self.feature_names),
                        "models_used": list(self.models.keys())
                    }
            
            except Exception as e:
                print(f"⚠️ Meta-classifier prediction failed: {e}")
                # Fall back to rule-based
        
        # Rule-based fallback (no RAG)
        return self._rule_based_prediction(module_outputs)
    
    def _rule_based_prediction(self, module_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """Rule-based prediction when trained model is not available (no RAG)"""
        ml_data = module_outputs.get('ml', {})
        groq_data = module_outputs.get('groq', {})
        heuristics_data = module_outputs.get('heuristics', {})
        
        # Component scores
        ml_score = ml_data.get('score', 0.5)
        ml_confidence = ml_data.get('confidence', 0.5)
        
        groq_verdict = groq_data.get('verdict', 'UNVERIFIABLE').upper()
        groq_confidence = groq_data.get('confidence', 0.5)
        
        # Map Groq verdict to score
        groq_score_mapping = {
            'TRUE': 0.9, 'LIKELY TRUE': 0.8, 'PROBABLY TRUE': 0.7,
            'MIXED': 0.5, 'UNVERIFIED': 0.5, 'UNVERIFIABLE': 0.5,
            'SUSPICIOUS': 0.4, 'PROBABLY FALSE': 0.3, 'LIKELY FALSE': 0.2, 'FALSE': 0.1
        }
        groq_score = groq_score_mapping.get(groq_verdict, 0.5)
        
        # Heuristics score
        suspicion_score = heuristics_data.get('suspicion_score', 0.5)
        clickbait_score = heuristics_data.get('clickbait_score', 0.5)
        sensational_score = heuristics_data.get('sensational_score', 0.5)
        heuristics_score = (suspicion_score + clickbait_score + sensational_score) / 3
        
        # Adjust weights based on confidence
        weights = self.rule_based_weights.copy()
        weights['ml'] *= ml_confidence
        weights['groq'] *= (groq_confidence / 100 if groq_confidence > 1 else groq_confidence)
        
        # Calculate weighted score
        scores = {
            'ml': ml_score,
            'groq': groq_score,
            'heuristics': heuristics_score
        }
        
        total_weight = sum(weights.values())
        if total_weight > 0:
            final_score = sum(scores[comp] * weights[comp] for comp in weights) / total_weight
        else:
            final_score = 0.5
        
        # Determine verdict
        if final_score >= 0.7:
            verdict = "TRUE"
            confidence = min(95, (final_score - 0.5) * 200)
        elif final_score <= 0.3:
            verdict = "FALSE"
            confidence = min(95, (0.5 - final_score) * 200)
        elif 0.4 <= final_score <= 0.6:
            verdict = "MIXED"
            confidence = 100 - abs(final_score - 0.5) * 200
        else:
            verdict = "UNVERIFIABLE"
            confidence = 50
        
        return {
            "verdict": verdict,
            "confidence": confidence,
            "score": final_score,
            "method": "rule_based_meta_classifier",
            "component_scores": scores,
            "weights": weights
        }
    
    def train(self, training_data: List[Dict[str, Any]], labels: List[str], test_size: float = 0.2):
        """
        Train meta-classifier on labeled data
        training_data: List of module_outputs dictionaries
        labels: List of true labels ('TRUE' or 'FALSE')
        """
        if len(training_data) < 10:
            print("⚠️ Not enough training data. Need at least 10 samples.")
            return
        
        print(f"🛈 Training meta-classifier on {len(training_data)} samples...")
        
        # Convert labels to binary
        label_mapping = {'TRUE': 1, 'FALSE': 0, 'MIXED': 0.5, 'UNVERIFIABLE': 0.5}
        y = np.array([label_mapping.get(label.upper(), 0.5) for label in labels])
        
        # Convert to binary for classification (TRUE=1, others=0)
        y_binary = np.array([1 if label.upper() == 'TRUE' else 0 for label in labels])
        
        # Extract features
        X = []
        for sample in training_data:
            features = self.extract_features(sample)
            X.append(features.flatten())
        
        X = np.array(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_binary, test_size=test_size, random_state=42
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train multiple models
        self.models = {}
        
        # 1. Random Forest
        print("  Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        rf_model.fit(X_train_scaled, y_train)
        self.models['random_forest'] = rf_model
        
        # 2. Gradient Boosting
        print("  Training Gradient Boosting...")
        gb_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        gb_model.fit(X_train_scaled, y_train)
        self.models['gradient_boosting'] = gb_model
        
        # 3. Logistic Regression
        print("  Training Logistic Regression...")
        lr_model = LogisticRegression(
            C=1.0,
            class_weight='balanced',
            random_state=42,
            max_iter=1000
        )
        lr_model.fit(X_train_scaled, y_train)
        self.models['logistic_regression'] = lr_model
        
        # 4. XGBoost (if available)
        try:
            print("  Training XGBoost...")
            xgb_model = xgb.XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )
            xgb_model.fit(X_train_scaled, y_train)
            self.models['xgboost'] = xgb_model
        except Exception as e:
            print(f"  XGBoost not available: {e}")
        
        # 5. SVM (for smaller datasets)
        if len(training_data) < 1000:
            print("  Training SVM...")
            svm_model = SVC(
                C=1.0,
                kernel='rbf',
                probability=True,
                class_weight='balanced',
                random_state=42
            )
            svm_model.fit(X_train_scaled, y_train)
            self.models['svm'] = svm_model
        
        # Create voting classifier
        print("  Creating ensemble...")
        estimators = [(name, model) for name, model in self.models.items()]
        voting_model = VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=[1.0] * len(estimators)
        )
        voting_model.fit(X_train_scaled, y_train)
        self.models['ensemble'] = voting_model
        
        # Evaluate models
        print("\n📊 Model Evaluation:")
        for name, model in self.models.items():
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            print(f"  {name}:")
            print(f"    Accuracy:  {accuracy:.3f}")
            print(f"    Precision: {precision:.3f}")
            print(f"    Recall:    {recall:.3f}")
            print(f"    F1-Score:  {f1:.3f}")
        
        self.is_trained = True
        self.save_model()
        
        print(f"✅ Meta-classifier trained with {len(self.models)} models")
    
    def save_model(self):
        """Save trained models and scaler"""
        if not self.models:
            return
        
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        save_data = {
            'models': self.models,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained,
            'rule_based_weights': self.rule_based_weights,
            'version': '1.0.0',
            'trained_date': datetime.now().isoformat()
        }
        
        with open(self.model_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"💾 Meta-classifier saved to {self.model_path}")
    
    def load_model(self):
        """Load trained models and scaler"""
        if not os.path.exists(self.model_path):
            print(f"ℹ️ No saved meta-classifier found at {self.model_path}")
            return
        
        try:
            with open(self.model_path, 'rb') as f:
                saved_data = pickle.load(f)
            
            self.models = saved_data.get('models', {})
            self.scaler = saved_data.get('scaler', StandardScaler())
            self.feature_names = saved_data.get('feature_names', [])
            self.is_trained = saved_data.get('is_trained', False)
            self.rule_based_weights = saved_data.get('rule_based_weights', self.rule_based_weights)
            
            print(f"✅ Meta-classifier loaded from {self.model_path}")
            print(f"   Models: {list(self.models.keys())}")
            print(f"   Features: {len(self.feature_names)}")
            
        except Exception as e:
            print(f"⚠️ Failed to load meta-classifier: {e}")
            self.models = {}
            self.is_trained = False
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from trained models"""
        if not self.models or 'random_forest' not in self.models:
            return {}
        
        rf_model = self.models['random_forest']
        
        if hasattr(rf_model, 'feature_importances_'):
            importances = rf_model.feature_importances_
            
            # Map to feature names
            feature_importance = {}
            for i, (name, importance) in enumerate(zip(self.feature_names, importances)):
                if i < len(importances):
                    feature_importance[name] = float(importance)
            
            return dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        
        return {}
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the trained meta-classifier"""
        return {
            "is_trained": self.is_trained,
            "model_count": len(self.models),
            "model_names": list(self.models.keys()),
            "feature_count": len(self.feature_names),
            "rule_based_weights": self.rule_based_weights,
            "feature_importance": self.get_feature_importance()
        }


class DataCollector:
    """
    Collects training data for meta-classifier
    """
    
    def __init__(self, data_file: str = "data/meta_classifier_training.json"):
        self.data_file = data_file
        self.training_data = []
        self.labels = []
        
        # Load existing data
        self.load_data()
    
    def add_sample(self, module_outputs: Dict[str, Any], true_label: str, source: str = ""):
        """
        Add a training sample
        true_label: 'TRUE', 'FALSE', 'MIXED', or 'UNVERIFIABLE'
        """
        sample = {
            "module_outputs": module_outputs,
            "true_label": true_label.upper(),
            "source": source,
            "timestamp": datetime.now().isoformat()
        }
        
        self.training_data.append(sample)
        self.labels.append(true_label.upper())
        
        print(f"📊 Training sample added: {true_label} from {source}")
        
        # Auto-save
        self.save_data()
    
    def load_data(self):
        """Load training data from file"""
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, 'r') as f:
                    data = json.load(f)
                
                if isinstance(data, list):
                    self.training_data = data
                    self.labels = [item.get('true_label', 'UNKNOWN') for item in data]
                    print(f"📂 Loaded {len(self.training_data)} training samples")
                else:
                    print("⚠️ Invalid training data format")
                    
            except Exception as e:
                print(f"⚠️ Failed to load training data: {e}")
    
    def save_data(self):
        """Save training data to file"""
        os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
        
        try:
            with open(self.data_file, 'w') as f:
                json.dump(self.training_data, f, indent=2, default=str)
            
            print(f"💾 Saved {len(self.training_data)} training samples")
            
        except Exception as e:
            print(f"⚠️ Failed to save training data: {e}")
    
    def get_training_sets(self) -> Tuple[List[Dict], List[str]]:
        """Get formatted training data for meta-classifier"""
        X = [item['module_outputs'] for item in self.training_data]
        y = self.labels
        return X, y
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about collected data"""
        label_counts = {}
        for label in self.labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        
        return {
            "total_samples": len(self.training_data),
            "label_distribution": label_counts,
            "sources": list(set(item.get('source', '') for item in self.training_data)),
            "first_sample": self.training_data[0]['timestamp'] if self.training_data else None,
            "last_sample": self.training_data[-1]['timestamp'] if self.training_data else None
        }
    
    def clear_data(self):
        """Clear all training data"""
        self.training_data = []
        self.labels = []
        print("🗑️ Training data cleared")


# Test function
def test_meta_classifier():
    """Test the meta-classifier"""
    print("\n🧪 Testing Meta-Classifier (No RAG)")
    print("="*60)
    
    # Create meta-classifier
    meta_clf = MetaClassifier("test_models/meta_classifier.pkl")
    
    # Create sample module outputs (no RAG)
    sample_outputs = {
        "ml": {
            "verdict": "FALSE",
            "confidence": 0.85,
            "score": 0.85,
            "features": ["sensational_language", "clickbait_pattern"]
        },
        "groq": {
            "verdict": "Likely False",
            "confidence": 80,
            "consistency_score": 0.9,
            "method": "chain_of_thought",
            "key_points": ["No credible sources", "Sensational wording"]
        },
        "heuristics": {
            "is_suspicious": True,
            "suspicion_score": 0.3,
            "clickbait_score": 0.2,
            "sensational_score": 0.1
        },
        "metadata": {
            "title": "BREAKING: SHOCKING discovery will CHANGE everything!"
        }
    }
    
    # Test prediction
    print("\n📝 Sample Module Outputs:")
    print(f"  ML: {sample_outputs['ml']['verdict']} ({sample_outputs['ml']['confidence']})")
    print(f"  Groq: {sample_outputs['groq']['verdict']}")
    print(f"  Heuristics: Suspicious={sample_outputs['heuristics']['is_suspicious']}")
    
    result = meta_clf.predict(sample_outputs)
    
    print(f"\n🎯 Meta-Classifier Result:")
    print(f"  Verdict: {result['verdict']}")
    print(f"  Confidence: {result['confidence']:.1f}%")
    print(f"  Score: {result['score']:.3f}")
    print(f"  Method: {result['method']}")
    
    # Test feature extraction
    features = meta_clf.extract_features(sample_outputs)
    print(f"\n🔍 Extracted Features:")
    print(f"  Feature count: {features.shape[1]}")
    print(f"  Feature names: {meta_clf.feature_names[:5]}...")
    
    # Get model info
    info = meta_clf.get_model_info()
    print(f"\n📊 Model Info:")
    print(f"  Trained: {info['is_trained']}")
    print(f"  Models: {info['model_names']}")
    
    # Test data collector
    print("\n📚 Testing Data Collector:")
    collector = DataCollector("test_data/training.json")
    collector.add_sample(sample_outputs, "FALSE", "test_case")
    
    stats = collector.get_stats()
    print(f"  Samples: {stats['total_samples']}")
    print(f"  Labels: {stats['label_distribution']}")
    
    print("\n✅ Meta-classifier test completed!")


if __name__ == "__main__":
    test_meta_classifier()