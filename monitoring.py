"""
Advanced Monitoring System for Fake News Detection
Real-time metrics, logging, alerting, and performance tracking
"""

import time
import json
import logging
import threading
import os
import functools
import sys
from typing import Dict, List, Any, Optional, Callable, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum

# Try to import psutil with fallback
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    print("⚠️ psutil not available. System metrics will be limited.")

# Try to import Prometheus with fallback
try:
    import prometheus_client
    from prometheus_client import Counter, Gauge, Histogram, Summary, Info
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    print("⚠️ Prometheus not available. Running without Prometheus metrics.")

# Alert levels
class AlertLevel(Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

@dataclass
class Alert:
    level: AlertLevel
    message: str
    source: str
    timestamp: datetime
    metadata: Dict[str, Any] = None
    
    def to_dict(self):
        return {
            "level": self.level.value,
            "message": self.message,
            "source": self.source,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata or {}
        }


class MonitoringSystem:
    """Advanced monitoring system with real-time metrics and alerts"""
    
    def __init__(self, app_name: str = "fake-news-detector"):
        self.app_name = app_name
        self.alerts: List[Alert] = []
        self.metrics_history = {}
        self.alert_handlers = []
        self.component_stats = {
            'ml': {'calls': 0, 'errors': 0, 'total_time': 0},
            'groq': {'calls': 0, 'errors': 0, 'total_time': 0},
            'rag': {'calls': 0, 'errors': 0, 'total_time': 0},
            'scoring': {'calls': 0, 'errors': 0, 'total_time': 0},
            'meta_classifier': {'calls': 0, 'errors': 0, 'total_time': 0},
            'calibration': {'calls': 0, 'errors': 0, 'total_time': 0},
            'verification': {'calls': 0, 'errors': 0, 'total_time': 0}
        }
        
        # System metrics cache (for when psutil is not available)
        self.system_metrics_cache = {
            'cpu_percent': 0.0,
            'memory_percent': 0.0,
            'disk_percent': 0.0,
            'last_updated': datetime.now()
        }
        
        # Setup logging
        self.setup_logging()
        
        # Initialize Prometheus metrics if available
        if PROMETHEUS_AVAILABLE:
            self.setup_prometheus_metrics()
        else:
            self.setup_builtin_metrics()
        
        # Start background monitoring
        self.monitoring_thread = threading.Thread(target=self._background_monitoring, daemon=True)
        self.monitoring_thread.start()
        
        # Log initialization
        self.add_alert(
            AlertLevel.INFO,
            f"Monitoring system initialized for {app_name}",
            "monitoring",
            {
                "version": "4.0.0", 
                "prometheus": PROMETHEUS_AVAILABLE,
                "psutil": PSUTIL_AVAILABLE
            }
        )
    
    def setup_logging(self):
        """Setup structured logging"""
        # Create logs directory if it doesn't exist
        os.makedirs("logs", exist_ok=True)
        
        # Configure root logger
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/application.log'),
                logging.StreamHandler()
            ]
        )
        
        # Additional loggers for components
        self.logger = logging.getLogger("monitoring")
        
        # Setup JSON logging for production (optional)
        self.enable_json_logging = os.getenv('ENVIRONMENT') == 'production'
    
    def setup_prometheus_metrics(self):
        """Setup Prometheus metrics"""
        # HTTP metrics
        self.request_count = Counter(
            'http_requests_total', 
            'Total HTTP Requests', 
            ['method', 'endpoint', 'status']
        )
        self.request_latency = Histogram(
            'http_request_duration_seconds', 
            'HTTP request latency', 
            ['endpoint']
        )
        self.response_size = Histogram(
            'http_response_size_bytes', 
            'Size of HTTP responses', 
            ['endpoint']
        )
        
        # Application metrics
        self.active_verifications = Gauge(
            'active_verifications',
            'Number of active verification requests'
        )
        self.verification_success = Counter(
            'verification_success_total',
            'Total successful verifications',
            ['verdict']
        )
        self.verification_failure = Counter(
            'verification_failure_total',
            'Total failed verifications',
            ['error_type']
        )
        
        # Component metrics
        self.component_latency = Histogram(
            'component_latency_seconds',
            'Component processing latency',
            ['component']
        )
        self.component_errors = Counter(
            'component_errors_total',
            'Component errors',
            ['component']
        )
        self.component_calls = Counter(
            'component_calls_total',
            'Component calls',
            ['component']
        )
        
        # System metrics (only if psutil is available)
        if PSUTIL_AVAILABLE:
            self.system_cpu = Gauge('system_cpu_percent', 'System CPU percentage')
            self.system_memory = Gauge('system_memory_percent', 'System memory percentage')
            self.system_disk = Gauge('system_disk_percent', 'System disk percentage')
        
        # Cache metrics
        self.cache_hits = Counter('cache_hits_total', 'Total cache hits', ['cache_type'])
        self.cache_misses = Counter('cache_misses_total', 'Total cache misses', ['cache_type'])
        
        # ML specific metrics
        self.ml_confidence = Histogram(
            'ml_confidence_distribution',
            'ML model confidence distribution',
            buckets=(0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
        )
        
        # Application info
        self.app_info = Info('app_info', 'Application information')
        self.app_info.info({
            'app_name': self.app_name,
            'version': '4.0.0',
            'environment': os.getenv('ENVIRONMENT', 'development'),
            'prometheus': 'enabled',
            'psutil': 'enabled' if PSUTIL_AVAILABLE else 'disabled'
        })
    
    def setup_builtin_metrics(self):
        """Setup built-in metrics for when Prometheus is not available"""
        self.logger.info("Using built-in metrics (Prometheus not available)")
        self.request_count_store = {}
        self.request_latency_store = {}
        self.component_stats_store = {}
        
        # Initialize stores
        for component in self.component_stats.keys():
            self.component_stats_store[component] = {
                'calls': 0,
                'errors': 0,
                'total_latency': 0.0
            }
    
    # Core monitoring methods
    def record_request(self, method: str, endpoint: str, status: int, duration: float, size: int = 0):
        """Record HTTP request metrics"""
        if PROMETHEUS_AVAILABLE:
            self.request_count.labels(method=method, endpoint=endpoint, status=status).inc()
            self.request_latency.labels(endpoint=endpoint).observe(duration)
            if size > 0:
                self.response_size.labels(endpoint=endpoint).observe(size)
        
        # Also store in history for both cases
        key = f"{method}_{endpoint}"
        if key not in self.metrics_history:
            self.metrics_history[key] = []
        
        self.metrics_history[key].append({
            'timestamp': datetime.now().isoformat(),
            'duration': duration,
            'status': status,
            'size': size
        })
        
        # Keep only last 1000 entries
        if len(self.metrics_history[key]) > 1000:
            self.metrics_history[key] = self.metrics_history[key][-1000:]
    
    def record_verification(self, verdict: str, confidence: float, duration: float, 
                          components: Dict[str, Any] = None):
        """Record verification metrics"""
        if PROMETHEUS_AVAILABLE:
            self.verification_success.labels(verdict=verdict).inc()
            self.component_latency.labels(component="verification").observe(duration)
        
        # Update component stats
        self.component_stats['verification']['calls'] += 1
        self.component_stats['verification']['total_time'] += duration
        
        if components:
            for component, data in components.items():
                if component in self.component_stats:
                    self.component_stats[component]['calls'] += 1
                    if 'error' in data:
                        self.component_stats[component]['errors'] += 1
                    if 'duration' in data:
                        self.component_stats[component]['total_time'] += data['duration']
    
    def record_component_operation(self, component: str, duration: float, success: bool = True, 
                                 error: str = None):
        """Record component operation metrics"""
        if PROMETHEUS_AVAILABLE:
            self.component_calls.labels(component=component).inc()
            self.component_latency.labels(component=component).observe(duration)
            if not success:
                self.component_errors.labels(component=component).inc()
        
        # Update component stats
        if component in self.component_stats:
            self.component_stats[component]['calls'] += 1
            self.component_stats[component]['total_time'] += duration
            if not success:
                self.component_stats[component]['errors'] += 1
                self.logger.warning(f"Component {component} error: {error}")
    
    def record_ml_prediction(self, confidence: float, label: str, duration: float):
        """Record ML prediction metrics"""
        if PROMETHEUS_AVAILABLE:
            self.ml_confidence.observe(confidence)
            self.component_latency.labels(component="ml").observe(duration)
        
        self.record_component_operation("ml", duration)
    
    def record_groq_prediction(self, confidence: float, verdict: str, duration: float):
        """Record Groq prediction metrics"""
        self.record_component_operation("groq", duration)
    
    def record_cache_operation(self, cache_type: str, hit: bool):
        """Record cache operation"""
        if PROMETHEUS_AVAILABLE:
            if hit:
                self.cache_hits.labels(cache_type=cache_type).inc()
            else:
                self.cache_misses.labels(cache_type=cache_type).inc()
    
    def record_error(self, error_type: str, component: str = None, details: str = None):
        """Record error"""
        if PROMETHEUS_AVAILABLE:
            self.verification_failure.labels(error_type=error_type).inc()
            if component:
                self.component_errors.labels(component=component).inc()
        
        # Log the error
        self.logger.error(f"Error [{error_type}] in {component}: {details}")
        
        # Create alert
        self.add_alert(
            AlertLevel.ERROR,
            f"{error_type} error in {component}" if component else error_type,
            component or "system",
            {"details": details, "type": error_type}
        )
    
    def add_alert(self, level: AlertLevel, message: str, source: str, metadata: Dict = None):
        """Add alert to monitoring system"""
        alert = Alert(
            level=level,
            message=message,
            source=source,
            timestamp=datetime.now(),
            metadata=metadata
        )
        
        self.alerts.append(alert)
        
        # Keep only last 1000 alerts
        if len(self.alerts) > 1000:
            self.alerts = self.alerts[-1000:]
        
        # Log based on alert level
        log_method = {
            AlertLevel.INFO: self.logger.info,
            AlertLevel.WARNING: self.logger.warning,
            AlertLevel.ERROR: self.logger.error,
            AlertLevel.CRITICAL: self.logger.critical
        }.get(level, self.logger.info)
        
        log_message = f"[{source}] {message}"
        if metadata:
            log_message += f" | Metadata: {metadata}"
        
        log_method(log_message)
        
        # Trigger alert handlers
        for handler in self.alert_handlers:
            try:
                handler(alert)
            except Exception as e:
                self.logger.error(f"Error in alert handler: {e}")
        
        return alert
    
    def add_alert_handler(self, handler: Callable):
        """Add alert handler function"""
        self.alert_handlers.append(handler)
    
    def get_recent_alerts(self, limit: int = 100, level: Optional[AlertLevel] = None) -> List[Dict]:
        """Get recent alerts"""
        filtered = self.alerts
        if level:
            filtered = [a for a in filtered if a.level == level]
        
        return [a.to_dict() for a in filtered[-limit:]]
    
    def get_system_metrics(self) -> Dict[str, Any]:
        """Get system metrics with fallback if psutil is not available"""
        if PSUTIL_AVAILABLE:
            try:
                cpu_percent = psutil.cpu_percent(interval=0.1)
                memory = psutil.virtual_memory()
                disk = psutil.disk_usage('/')
                
                if PROMETHEUS_AVAILABLE:
                    self.system_cpu.set(cpu_percent)
                    self.system_memory.set(memory.percent)
                    self.system_disk.set(disk.percent)
                
                # Update cache
                self.system_metrics_cache = {
                    'cpu_percent': cpu_percent,
                    'memory_percent': memory.percent,
                    'disk_percent': disk.percent,
                    'memory_used_gb': memory.used / (1024**3),
                    'memory_total_gb': memory.total / (1024**3),
                    'disk_used_gb': disk.used / (1024**3),
                    'disk_total_gb': disk.total / (1024**3),
                    'last_updated': datetime.now()
                }
                
                return self.system_metrics_cache
                
            except Exception as e:
                self.logger.warning(f"Failed to get system metrics: {e}")
                # Return cached values
                return self.system_metrics_cache
        else:
            # Return simulated/placeholder values when psutil is not available
            current_time = datetime.now()
            # Simulate some variation in metrics for demonstration
            import random
            base_cpu = 20.0 + (current_time.minute % 60) * 0.5
            base_memory = 50.0 + (current_time.second % 60) * 0.2
            
            return {
                'cpu_percent': base_cpu + random.uniform(-5, 5),
                'memory_percent': base_memory + random.uniform(-2, 2),
                'disk_percent': 30.0 + random.uniform(-5, 5),
                'memory_used_gb': 4.0,
                'memory_total_gb': 8.0,
                'disk_used_gb': 100.0,
                'disk_total_gb': 500.0,
                'last_updated': current_time,
                'simulated': True  # Flag to indicate these are simulated values
            }
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get comprehensive metrics summary"""
        # Get system metrics
        system_metrics = self.get_system_metrics()
        
        # Calculate alert statistics
        alert_stats = {}
        for level in AlertLevel:
            alert_stats[level.value] = len([a for a in self.alerts if a.level == level])
        
        # Calculate component statistics
        component_stats = {}
        for component, stats in self.component_stats.items():
            if stats['calls'] > 0:
                avg_time = stats['total_time'] / stats['calls'] if stats['calls'] > 0 else 0
                error_rate = stats['errors'] / stats['calls'] if stats['calls'] > 0 else 0
                component_stats[component] = {
                    'calls': stats['calls'],
                    'errors': stats['errors'],
                    'error_rate': error_rate,
                    'avg_time_ms': avg_time * 1000,
                    'total_time_s': stats['total_time']
                }
        
        # Calculate request statistics
        request_stats = {}
        for endpoint, metrics in self.metrics_history.items():
            if metrics:
                durations = [m['duration'] for m in metrics]
                statuses = [m['status'] for m in metrics]
                request_stats[endpoint] = {
                    'count': len(metrics),
                    'avg_duration_ms': (sum(durations) / len(durations)) * 1000 if durations else 0,
                    'success_rate': sum(1 for s in statuses if 200 <= s < 300) / len(statuses) if statuses else 0,
                    'last_hour': len([m for m in metrics if datetime.fromisoformat(m['timestamp']) > datetime.now() - timedelta(hours=1)])
                }
        
        return {
            "timestamp": datetime.now().isoformat(),
            "system": {
                "cpu_percent": system_metrics.get('cpu_percent', 0),
                "memory_percent": system_metrics.get('memory_percent', 0),
                "memory_used_gb": system_metrics.get('memory_used_gb', 0),
                "memory_total_gb": system_metrics.get('memory_total_gb', 0),
                "disk_percent": system_metrics.get('disk_percent', 0),
                "disk_used_gb": system_metrics.get('disk_used_gb', 0),
                "disk_total_gb": system_metrics.get('disk_total_gb', 0),
                "simulated": system_metrics.get('simulated', False)
            },
            "alerts": {
                "total": len(self.alerts),
                "by_level": alert_stats,
                "recent": len([a for a in self.alerts if a.timestamp > datetime.now() - timedelta(hours=1)])
            },
            "components": component_stats,
            "requests": request_stats,
            "prometheus_enabled": PROMETHEUS_AVAILABLE,
            "psutil_available": PSUTIL_AVAILABLE
        }
    
    def _background_monitoring(self):
        """Background monitoring thread"""
        while True:
            try:
                # Update active verifications
                if PROMETHEUS_AVAILABLE:
                    self.active_verifications.set(self._estimate_active_verifications())
                
                # Check system health (only if psutil is available)
                if PSUTIL_AVAILABLE:
                    self._check_system_health()
                
                # Clean up old data
                self._cleanup_old_data()
                
                # Log periodic status every 5 minutes
                if int(time.time()) % 300 == 0:
                    self._log_periodic_status()
                
            except Exception as e:
                self.logger.error(f"Error in background monitoring: {e}")
            
            time.sleep(60)  # Check every minute
    
    def _estimate_active_verifications(self) -> int:
        """Estimate active verification requests"""
        # Count active verification requests in the last 5 minutes
        recent_requests = 0
        cutoff = datetime.now() - timedelta(minutes=5)
        
        for endpoint, metrics in self.metrics_history.items():
            if endpoint.endswith("/api/verify"):
                recent_requests += len([
                    m for m in metrics 
                    if datetime.fromisoformat(m['timestamp']) > cutoff
                ])
        
        return min(recent_requests, 100)  # Cap at 100
    
    def _check_system_health(self):
        """Check system health and generate alerts if needed"""
        if not PSUTIL_AVAILABLE:
            return
            
        try:
            system_metrics = self.get_system_metrics()
            memory_percent = system_metrics.get('memory_percent', 0)
            disk_percent = system_metrics.get('disk_percent', 0)
            
            # Check memory
            if memory_percent > 90:
                self.add_alert(
                    AlertLevel.CRITICAL,
                    f"Memory usage critical: {memory_percent}%",
                    "system_monitor",
                    {"memory_percent": memory_percent}
                )
            elif memory_percent > 80:
                self.add_alert(
                    AlertLevel.WARNING,
                    f"Memory usage high: {memory_percent}%",
                    "system_monitor",
                    {"memory_percent": memory_percent}
                )
            
            # Check disk
            if disk_percent > 90:
                self.add_alert(
                    AlertLevel.CRITICAL,
                    f"Disk usage critical: {disk_percent}%",
                    "system_monitor",
                    {"disk_percent": disk_percent}
                )
            elif disk_percent > 85:
                self.add_alert(
                    AlertLevel.WARNING,
                    f"Disk usage high: {disk_percent}%",
                    "system_monitor",
                    {"disk_percent": disk_percent}
                )
            
            # Check component error rates
            for component, stats in self.component_stats.items():
                if stats['calls'] >= 10:  # Only check if we have enough data
                    error_rate = stats['errors'] / stats['calls']
                    if error_rate > 0.3:  # 30% error rate threshold
                        self.add_alert(
                            AlertLevel.WARNING,
                            f"High error rate in {component}: {error_rate:.1%}",
                            "component_monitor",
                            {
                                "component": component,
                                "error_rate": error_rate,
                                "calls": stats['calls'],
                                "errors": stats['errors']
                            }
                        )
                    
        except Exception as e:
            self.logger.error(f"Error checking system health: {e}")
    
    def _cleanup_old_data(self):
        """Clean up old alerts and metrics"""
        # Keep only alerts from last 7 days
        cutoff = datetime.now() - timedelta(days=7)
        self.alerts = [a for a in self.alerts if a.timestamp > cutoff]
        
        # Clean up old metrics history
        for endpoint in list(self.metrics_history.keys()):
            self.metrics_history[endpoint] = [
                m for m in self.metrics_history[endpoint]
                if datetime.fromisoformat(m['timestamp']) > datetime.now() - timedelta(days=1)
            ]
            if not self.metrics_history[endpoint]:
                del self.metrics_history[endpoint]
    
    def _log_periodic_status(self):
        """Log periodic system status"""
        summary = self.get_metrics_summary()
        
        self.logger.info(
            f"Periodic system status - CPU: {summary['system']['cpu_percent']:.1f}%, "
            f"Memory: {summary['system']['memory_percent']:.1f}%, "
            f"Alerts: {summary['alerts']['total']}, "
            f"Components: {len(summary['components'])}"
        )
    
    def create_performance_report(self, timeframe_hours: int = 24) -> Dict[str, Any]:
        """Create performance report for given timeframe"""
        # Calculate metrics from timeframe
        cutoff = datetime.now() - timedelta(hours=timeframe_hours)
        
        total_requests = 0
        total_duration = 0
        successful_requests = 0
        
        for endpoint, metrics in self.metrics_history.items():
            timeframe_metrics = [
                m for m in metrics 
                if datetime.fromisoformat(m['timestamp']) > cutoff
            ]
            
            total_requests += len(timeframe_metrics)
            total_duration += sum(m['duration'] for m in timeframe_metrics)
            successful_requests += sum(1 for m in timeframe_metrics if 200 <= m['status'] < 300)
        
        avg_latency = total_duration / total_requests if total_requests > 0 else 0
        error_rate = 1 - (successful_requests / total_requests) if total_requests > 0 else 0
        
        # Generate recommendations
        recommendations = []
        if avg_latency > 2.0:  # More than 2 seconds
            recommendations.append("Consider optimizing ML model or adding caching")
        if error_rate > 0.1:  # More than 10% error rate
            recommendations.append("Investigate error sources and add retry logic")
        
        return {
            "timeframe_hours": timeframe_hours,
            "start_time": cutoff.isoformat(),
            "end_time": datetime.now().isoformat(),
            "total_requests": total_requests,
            "average_latency_ms": avg_latency * 1000,
            "error_rate": error_rate,
            "cache_hit_rate": 0,  # Placeholder
            "alerts_summary": self.get_recent_alerts(limit=50),
            "recommendations": recommendations,
            "component_health": self.get_metrics_summary()['components']
        }
    
    def reset_component_stats(self):
        """Reset component statistics"""
        for component in self.component_stats:
            self.component_stats[component] = {'calls': 0, 'errors': 0, 'total_time': 0}
        self.logger.info("Component statistics reset")


class PerformanceTracker:
    """Track performance of specific operations"""
    
    def __init__(self, monitoring: MonitoringSystem):
        self.monitoring = monitoring
        self.operations = {}
        self.current_traces = {}
    
    def track_operation(self, operation_name: str, component: str = None):
        """Decorator to track operation performance"""
        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                trace_id = f"{operation_name}_{int(time.time()*1000)}"
                start_time = time.time()
                
                # Start trace
                self.current_traces[trace_id] = {
                    'operation': operation_name,
                    'component': component or operation_name,
                    'start_time': start_time,
                    'args': str(args)[:100] if args else "",
                    'kwargs': str(kwargs)[:100] if kwargs else ""
                }
                
                try:
                    result = func(*args, **kwargs)
                    duration = time.time() - start_time
                    
                    # Record successful operation
                    self.monitoring.record_component_operation(
                        component or operation_name,
                        duration,
                        success=True
                    )
                    
                    # Update operation stats
                    if operation_name not in self.operations:
                        self.operations[operation_name] = {
                            'count': 0,
                            'total_duration': 0,
                            'errors': 0,
                            'min_duration': float('inf'),
                            'max_duration': 0
                        }
                    
                    stats = self.operations[operation_name]
                    stats['count'] += 1
                    stats['total_duration'] += duration
                    stats['min_duration'] = min(stats['min_duration'], duration)
                    stats['max_duration'] = max(stats['max_duration'], duration)
                    
                    # Update trace
                    self.current_traces[trace_id].update({
                        'end_time': time.time(),
                        'duration': duration,
                        'success': True,
                        'result': str(result)[:200] if result else ""
                    })
                    
                    return result
                    
                except Exception as e:
                    duration = time.time() - start_time
                    
                    # Record failed operation
                    self.monitoring.record_component_operation(
                        component or operation_name,
                        duration,
                        success=False,
                        error=str(e)
                    )
                    
                    # Update error stats
                    if operation_name not in self.operations:
                        self.operations[operation_name] = {
                            'count': 0,
                            'total_duration': 0,
                            'errors': 0,
                            'min_duration': float('inf'),
                            'max_duration': 0
                        }
                    
                    stats = self.operations[operation_name]
                    stats['errors'] += 1
                    
                    # Update trace with error
                    self.current_traces[trace_id].update({
                        'end_time': time.time(),
                        'duration': duration,
                        'success': False,
                        'error': str(e)
                    })
                    
                    raise e
                
                finally:
                    # Clean up old traces
                    self._cleanup_old_traces()
            
            return wrapper
        return decorator
    
    def _cleanup_old_traces(self):
        """Clean up old traces"""
        cutoff = time.time() - 3600  # Keep traces from last hour
        self.current_traces = {
            k: v for k, v in self.current_traces.items()
            if 'start_time' in v and v['start_time'] > cutoff
        }
    
    def get_operation_stats(self, operation_name: str = None) -> Dict[str, Any]:
        """Get operation statistics"""
        if operation_name:
            return self.operations.get(operation_name, {})
        
        # Aggregate stats
        total_count = sum(op['count'] for op in self.operations.values())
        total_errors = sum(op['errors'] for op in self.operations.values())
        total_duration = sum(op['total_duration'] for op in self.operations.values())
        
        avg_duration = total_duration / total_count if total_count > 0 else 0
        error_rate = total_errors / total_count if total_count > 0 else 0
        
        # Calculate details for each operation
        operation_details = {}
        for op_name, stats in self.operations.items():
            if stats['count'] > 0:
                operation_details[op_name] = {
                    "count": stats['count'],
                    "errors": stats['errors'],
                    "error_rate": stats['errors'] / stats['count'] if stats['count'] > 0 else 0,
                    "avg_duration_ms": (stats['total_duration'] / stats['count']) * 1000,
                    "min_duration_ms": stats['min_duration'] * 1000,
                    "max_duration_ms": stats['max_duration'] * 1000
                }
        
        return {
            "total_operations": total_count,
            "total_errors": total_errors,
            "error_rate": error_rate,
            "average_duration_ms": avg_duration * 1000,
            "total_duration_s": total_duration,
            "active_traces": len(self.current_traces),
            "operations": operation_details
        }
    
    def get_active_traces(self) -> List[Dict]:
        """Get currently active traces"""
        traces = []
        for trace_id, trace_data in self.current_traces.items():
            if 'end_time' not in trace_data:  # Still running
                duration = time.time() - trace_data['start_time']
                traces.append({
                    'trace_id': trace_id,
                    'operation': trace_data['operation'],
                    'component': trace_data['component'],
                    'duration_s': duration,
                    'status': 'running',
                    'start_time': datetime.fromtimestamp(trace_data['start_time']).isoformat()
                })
        
        return traces


# Singleton monitoring instance
_monitoring_instance = None
_performance_tracker = None

def get_monitoring_system() -> MonitoringSystem:
    """Get monitoring system instance"""
    global _monitoring_instance
    if _monitoring_instance is None:
        _monitoring_instance = MonitoringSystem()
    return _monitoring_instance

def get_performance_tracker() -> PerformanceTracker:
    """Get performance tracker instance"""
    global _performance_tracker
    if _performance_tracker is None:
        _performance_tracker = PerformanceTracker(get_monitoring_system())
    return _performance_tracker


# Export common alert levels for easy access
INFO = AlertLevel.INFO
WARNING = AlertLevel.WARNING
ERROR = AlertLevel.ERROR
CRITICAL = AlertLevel.CRITICAL


# Test the monitoring system
if __name__ == "__main__":
    print("🧪 Testing Monitoring System (with fallbacks)")
    print("="*60)
    
    monitoring = get_monitoring_system()
    tracker = get_performance_tracker()
    
    print(f"✅ Monitoring initialized")
    print(f"   Prometheus available: {PROMETHEUS_AVAILABLE}")
    print(f"   psutil available: {PSUTIL_AVAILABLE}")
    
    # Test metrics recording
    monitoring.record_request("GET", "/api/verify", 200, 0.15, 1024)
    monitoring.record_request("POST", "/api/verify", 500, 2.5, 512)
    monitoring.record_component_operation("ml", 1.23)
    monitoring.record_component_operation("groq", 0.85)
    monitoring.record_component_operation("rag", 0.42)
    monitoring.record_error("test_error", "testing", "Test error details")
    
    # Test alerts
    monitoring.add_alert(
        INFO,
        "Test alert",
        "test",
        {"test": True}
    )
    
    # Test performance tracker
    @tracker.track_operation("test_operation", "testing")
    def test_function():
        time.sleep(0.05)
        return "success"
    
    test_function()
    
    # Get summary
    summary = monitoring.get_metrics_summary()
    print(f"\n📊 System Summary:")
    print(f"  CPU: {summary['system']['cpu_percent']:.1f}%")
    print(f"  Memory: {summary['system']['memory_percent']:.1f}%")
    print(f"  Disk: {summary['system']['disk_percent']:.1f}%")
    print(f"  Total Alerts: {summary['alerts']['total']}")
    print(f"  Component Stats: {list(summary['components'].keys())}")
    
    # Get operation stats
    op_stats = tracker.get_operation_stats()
    print(f"\n⚡ Operation Statistics:")
    print(f"  Total Operations: {op_stats['total_operations']}")
    print(f"  Error Rate: {op_stats['error_rate']:.1%}")
    
    # Get recent alerts
    alerts = monitoring.get_recent_alerts(limit=3)
    print(f"\n🚨 Recent Alerts:")
    for alert in alerts:
        print(f"  [{alert['level']}] {alert['message']}")
    
    print("\n✅ Monitoring system test completed!")