/** 
 * RealityCheck - Main Application JavaScript (UPDATED)
 * Now supports: OPINION, MOSTLY_TRUE, HALF_TRUE, MISLEADING, etc.
 * Shows missing context and uncertainty probability.
 */

class RealityCheckApp {
    constructor() {
        this.articles = [];
        this.filteredArticles = [];
        this.currentPage = 1;
        this.articlesPerPage = 12;
        this.currentTab = 'all';
        this.isLoading = false;
        this.autoRefreshInterval = null;
        this.currentArticle = null;
        
        this.baseUrl = window.location.origin;
        this.endpoints = {
            latest: `${this.baseUrl}/api/latest`,
            fakeNews: `${this.baseUrl}/api/fake_news`,
            verifiedNews: `${this.baseUrl}/api/verified_news`,
            suspiciousNews: `${this.baseUrl}/api/suspicious_news`,
            verify: `${this.baseUrl}/api/verify`,
            stats: `${this.baseUrl}/api/stats`,
            health: `${this.baseUrl}/api/health`
        };
        
        // Standardized verdict mapping – extended with new categories
        this.verdictDisplayMap = {
            'TRUE': { label: 'Verified', class: 'verified' },
            'MOSTLY_TRUE': { label: 'Mostly True', class: 'verified' },
            'HALF_TRUE': { label: 'Half True', class: 'suspicious' },
            'MOSTLY_FALSE': { label: 'Mostly False', class: 'fake' },
            'FALSE': { label: 'False', class: 'fake' },
            'MISLEADING': { label: 'Misleading', class: 'fake' },
            'UNVERIFIABLE': { label: 'Unverifiable', class: 'unclassified' },
            'OPINION': { label: 'Opinion', class: 'opinion' },
            // legacy compat
            'LIKELY_TRUE': { label: 'Likely True', class: 'verified' },
            'PROBABLY_TRUE': { label: 'Probably True', class: 'verified' },
            'LIKELY_FALSE': { label: 'Likely False', class: 'fake' },
            'PROBABLY_FALSE': { label: 'Probably False', class: 'fake' },
            'MIXED': { label: 'Mixed', class: 'suspicious' },
            'SUSPICIOUS': { label: 'Suspicious', class: 'suspicious' },
            'UNVERIFIED': { label: 'Unverified', class: 'unclassified' },
            'UNCERTAIN': { label: 'Uncertain', class: 'unclassified' }
        };
        
        this.init();
    }
    
    init() {
        this.bindEvents();
        this.checkBackendHealth();
        this.loadArticles();
        this.startAutoRefresh();
        
        // Load saved theme
        const savedTheme = localStorage.getItem('theme');
        if (savedTheme === 'dark') {
            document.body.classList.add('dark-theme');
            document.getElementById('theme-toggle').innerHTML = '<i class="fas fa-sun"></i> Light Mode';
        }
        
        // Update character count
        document.getElementById('verify-summary').addEventListener('input', (e) => {
            document.getElementById('char-count').textContent = e.target.value.length;
        });
    }
    
    bindEvents() {
        document.getElementById('theme-toggle').addEventListener('click', () => this.toggleTheme());
        document.getElementById('refresh-all').addEventListener('click', () => this.loadArticles());
        
        document.querySelectorAll('.tab-btn').forEach(tab => {
            tab.addEventListener('click', (e) => this.switchTab(e.currentTarget));
        });
        
        document.getElementById('search-input').addEventListener('input', () => this.filterArticles());
        document.getElementById('source-filter').addEventListener('change', () => this.filterArticles());
        document.getElementById('confidence-filter').addEventListener('change', () => this.filterArticles());
        document.getElementById('sort-filter').addEventListener('change', () => this.sortAndRender());
        
        document.getElementById('prev-btn').addEventListener('click', () => this.prevPage());
        document.getElementById('next-btn').addEventListener('click', () => this.nextPage());
        
        document.getElementById('verify-submit').addEventListener('click', () => this.verifyCustomArticle());
        document.getElementById('verify-clear').addEventListener('click', () => this.clearVerifierForm());
        
        document.querySelector('.close-modal').addEventListener('click', () => this.closeModal());
        document.getElementById('copy-link').addEventListener('click', () => this.copyArticleLink());
        
        document.getElementById('article-modal').addEventListener('click', (e) => {
            if (e.target.id === 'article-modal') this.closeModal();
        });
    }
    
    async checkBackendHealth() {
        try {
            const response = await fetch(this.endpoints.health);
            if (response.ok) {
                const data = await response.json();
                console.log('Backend health:', data);
                document.getElementById('backend-status').textContent = 'Connected';
                document.getElementById('backend-status').style.color = '#4CAF50';
                this.showToast('Backend connected successfully!', 'success');
                return true;
            }
        } catch (error) {
            console.error('Backend health check failed:', error);
            document.getElementById('backend-status').textContent = 'Disconnected';
            document.getElementById('backend-status').style.color = '#f44336';
            this.showToast('Backend connection failed. Using demo mode.', 'warning');
            this.useDemoMode();
            return false;
        }
    }
    
    async loadArticles() {
        if (this.isLoading) return;
        
        this.isLoading = true;
        this.setStatus('Loading articles...', true);
        
        try {
            const endpoint = this.getCurrentEndpoint();
            const response = await fetch(endpoint);
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
            }
            
            const data = await response.json();
            
            if (Array.isArray(data)) {
                this.articles = data;
            } else if (data.articles && Array.isArray(data.articles)) {
                this.articles = data.articles;
            } else {
                this.articles = [];
            }
            
            this.processArticles();
            this.filterArticles();
            await this.updateStats();
            this.setStatus(`Loaded ${this.articles.length} articles`, false);
            
        } catch (error) {
            console.error('Error loading articles:', error);
            this.setStatus('Failed to load articles', false);
            this.showToast('Error loading articles. Using demo data.', 'error');
            this.useDemoMode();
        } finally {
            this.isLoading = false;
        }
    }
    
    getCurrentEndpoint() {
        switch(this.currentTab) {
            case 'fake_news': return this.endpoints.fakeNews;
            case 'verified_news': return this.endpoints.verifiedNews;
            case 'suspicious': return this.endpoints.suspiciousNews;
            default: return this.endpoints.latest;
        }
    }
    
    processArticles() {
        this.articles = this.articles.map(article => {
            return {
                id: article.id || `article_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`,
                title: article.title || 'Untitled Article',
                summary: article.summary || article.content || 'No summary available',
                source: article.source || 'Unknown Source',
                source_name: article.source_name || article.source || 'Unknown Source',
                category: article.category || 'unclassified',
                classification_method: article.classification_method || 'unknown',
                published: article.published || new Date().toISOString(),
                fetched_at: article.fetched_at || new Date().toISOString(),
                word_count: article.word_count || 0,
                link: article.link || article.url || '#',
                domain: article.domain || this.extractDomain(article.source),
                confidence: article.confidence || 50,
                score: article.score || 0.5,
                verdict: article.verdict || this.getVerdictFromCategory(article.category)
            };
        });
    }
    
    getVerdictFromCategory(category) {
        const mapping = {
            'verified_news': 'TRUE',
            'fake_news': 'FALSE',
            'suspicious': 'SUSPICIOUS',
            'unclassified': 'UNVERIFIABLE',
            'opinion': 'OPINION'
        };
        return mapping[category] || 'UNVERIFIABLE';
    }
    
    extractDomain(url) {
        try {
            if (!url || !url.includes('://')) return 'unknown';
            return new URL(url).hostname.replace('www.', '');
        } catch (e) {
            return 'unknown';
        }
    }
    
    switchTab(tabElement) {
        document.querySelectorAll('.tab-btn').forEach(tab => tab.classList.remove('active'));
        tabElement.classList.add('active');
        this.currentTab = tabElement.getAttribute('data-tab');
        this.currentPage = 1;
        this.loadArticles();
    }
    
    filterArticles() {
        const searchTerm = document.getElementById('search-input').value.toLowerCase();
        const sourceFilter = document.getElementById('source-filter').value;
        const confidenceFilter = document.getElementById('confidence-filter').value;
        
        this.filteredArticles = this.articles.filter(article => {
            const matchesSearch = !searchTerm || 
                article.title.toLowerCase().includes(searchTerm) ||
                article.summary.toLowerCase().includes(searchTerm) ||
                article.source.toLowerCase().includes(searchTerm);
            
            const matchesSource = !sourceFilter || 
                article.domain.includes(sourceFilter) ||
                article.source_name.toLowerCase().includes(sourceFilter.toLowerCase());
            
            let matchesConfidence = true;
            const confidence = article.confidence || 50;
            if (confidenceFilter === 'High') {
                matchesConfidence = confidence >= 70;
            } else if (confidenceFilter === 'Medium') {
                matchesConfidence = confidence >= 50 && confidence < 70;
            } else if (confidenceFilter === 'Low') {
                matchesConfidence = confidence < 50;
            }
            
            return matchesSearch && matchesSource && matchesConfidence;
        });
        
        this.sortAndRender();
    }
    
    sortAndRender() {
        const sortBy = document.getElementById('sort-filter').value;
        
        this.filteredArticles.sort((a, b) => {
            switch(sortBy) {
                case 'newest':
                    return new Date(b.published) - new Date(a.published);
                case 'oldest':
                    return new Date(a.published) - new Date(b.published);
                case 'title':
                    return a.title.localeCompare(b.title);
                default:
                    return 0;
            }
        });
        
        this.renderArticles();
        this.updatePagination();
    }
    
    renderArticles() {
        const grid = document.getElementById('articles-grid');
        if (this.filteredArticles.length === 0) {
            grid.innerHTML = `
                <div class="empty-state">
                    <i class="fas fa-newspaper fa-3x"></i>
                    <h3>No Articles Found</h3>
                    <p>Try adjusting your filters or refresh the page.</p>
                </div>
            `;
            return;
        }
        
        const startIndex = (this.currentPage - 1) * this.articlesPerPage;
        const endIndex = startIndex + this.articlesPerPage;
        const pageArticles = this.filteredArticles.slice(startIndex, endIndex);
        
        grid.innerHTML = pageArticles.map(article => this.createArticleCard(article)).join('');
        
        document.querySelectorAll('.article-card').forEach(card => {
            card.addEventListener('click', (e) => {
                const articleId = card.getAttribute('data-id');
                const article = this.articles.find(a => a.id === articleId);
                if (article) {
                    this.showArticleModal(article);
                }
            });
        });
    }
    
    createArticleCard(article) {
        const categoryClass = article.category || 'unclassified';
        const categoryLabel = this.formatCategoryLabel(article.category);
        const date = this.formatDate(article.published);
        
        let summary = article.summary || 'No summary available';
        summary = summary.replace(/<[^>]*>/g, '');
        summary = summary.substring(0, 150);
        
        return `
            <div class="article-card" data-id="${article.id}">
                <div class="article-header">
                    <span class="article-category ${categoryClass}">${categoryLabel}</span>
                    <span class="article-date">${date}</span>
                </div>
                <h3 class="article-title" title="${article.title}">
                    ${article.title.substring(0, 80)}${article.title.length > 80 ? '...' : ''}
                </h3>
                <p class="article-summary" title="${summary}">
                    ${summary}${summary.length >= 150 ? '...' : ''}
                </p>
                <div class="article-footer">
                    <span class="article-source">
                        <i class="fas fa-newspaper"></i> 
                        ${article.source_name.substring(0, 20)}${article.source_name.length > 20 ? '...' : ''}
                    </span>
                </div>
            </div>
        `;
    }
    
    formatCategoryLabel(category) {
        const labels = {
            'fake_news': 'Misleading',
            'verified_news': 'Verified',
            'suspicious': 'Suspicious',
            'unclassified': 'Unclassified',
            'opinion': 'Opinion'
        };
        return labels[category] || 'Unknown';
    }
    
    formatDate(dateString) {
        try {
            const date = new Date(dateString);
            const now = new Date();
            const diffMs = now - date;
            const diffHours = Math.floor(diffMs / (1000 * 60 * 60));
            
            if (diffHours < 1) return 'Just now';
            if (diffHours < 24) return `${diffHours}h ago`;
            if (diffHours < 168) return `${Math.floor(diffHours/24)}d ago`;
            
            return date.toLocaleDateString([], { month: 'short', day: 'numeric' });
        } catch (e) {
            return 'Unknown';
        }
    }
    
    updatePagination() {
        const totalPages = Math.ceil(this.filteredArticles.length / this.articlesPerPage);
        const prevBtn = document.getElementById('prev-btn');
        const nextBtn = document.getElementById('next-btn');
        
        document.getElementById('current-page').textContent = this.currentPage;
        document.getElementById('total-pages').textContent = totalPages || 1;
        document.getElementById('visible-count').textContent = this.filteredArticles.length;
        
        prevBtn.disabled = this.currentPage === 1;
        nextBtn.disabled = this.currentPage === totalPages || totalPages === 0;
    }
    
    prevPage() {
        if (this.currentPage > 1) {
            this.currentPage--;
            this.renderArticles();
            this.updatePagination();
        }
    }
    
    nextPage() {
        const totalPages = Math.ceil(this.filteredArticles.length / this.articlesPerPage);
        if (this.currentPage < totalPages) {
            this.currentPage++;
            this.renderArticles();
            this.updatePagination();
        }
    }
    
    async updateStats() {
        try {
            const response = await fetch(this.endpoints.stats);
            if (response.ok) {
                const data = await response.json();
                document.getElementById('total-articles').textContent = data.total_articles || 0;
                document.getElementById('fake-count').textContent = data.fake_news || 0;
                document.getElementById('verified-count').textContent = data.verified_news || 0;
                document.getElementById('suspicious-count').textContent = data.suspicious || 0;
                
                document.getElementById('all-badge').textContent = data.total_articles || 0;
                document.getElementById('fake-badge').textContent = data.fake_news || 0;
                document.getElementById('verified-badge').textContent = data.verified_news || 0;
                document.getElementById('suspicious-badge').textContent = data.suspicious || 0;
                
                const now = new Date();
                document.getElementById('last-updated').textContent = 
                    `Last updated: ${now.toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'})}`;
                document.getElementById('last-updated-stat').textContent = 'Just now';
            }
        } catch (error) {
            console.error('Error updating stats:', error);
        }
    }
    
    async verifyCustomArticle() {
        const title = document.getElementById('verify-title').value.trim();
        const summary = document.getElementById('verify-summary').value.trim();
        const link = document.getElementById('verify-link').value.trim();
        const source = document.getElementById('verify-source').value.trim();
        
        if (!title) {
            this.showToast('Please enter an article title', 'warning');
            return;
        }
        
        if (!summary) {
            this.showToast('Please enter article content for analysis', 'warning');
            return;
        }
        
        this.setStatus('Analyzing article...', true);
        
        try {
            const payload = { title, summary, link, source };
            const response = await fetch(this.endpoints.verify, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) throw new Error('Verification failed');
            
            const result = await response.json();
            this.displayVerificationResult(result);
            this.setStatus('Analysis complete', false);
            this.showToast('Article analysis complete!', 'success');
            
        } catch (error) {
            console.error('Verification error:', error);
            this.setStatus('Analysis failed', false);
            this.showToast('Error analyzing article', 'error');
            this.displayMockVerificationResult(title, summary);
        }
    }
    
    // ==============================================
    // DISPLAY VERIFICATION RESULT – FULLY CORRECTED VERSION
    // ==============================================
    displayVerificationResult(result) {
        const resultBox = document.getElementById('result-box');
        const confidenceMeter = document.getElementById('confidence-meter-fill');
        const confidenceValue = document.getElementById('confidence-value');
        
        // Verdict & display label (normalised to uppercase for safe comparison)
        const verdictUpper = (result.verdict || 'UNVERIFIABLE').toUpperCase();
        const displayLabel = result.display_label || this.getDisplayLabel(verdictUpper);
        let confidence = result.confidence || 50;
        if (typeof confidence === 'string') confidence = parseFloat(confidence) || 50;
        confidence = Math.max(0, Math.min(100, confidence));
        
        // ===== FIXED: Probabilities – handle OPINION separately =====
        let realProb, fakeProb, uncertainProb;
        
        if (verdictUpper === 'OPINION') {
            // Opinion pieces do not make factual claims
            realProb = 0;
            fakeProb  = 0;
            uncertainProb = 100;
        } else if (result.real_probability !== undefined && result.fake_probability !== undefined) {
            realProb      = result.real_probability;
            fakeProb      = result.fake_probability;
            uncertainProb = result.uncertain_probability !== undefined
                            ? result.uncertain_probability
                            : Math.max(0, 100 - realProb - fakeProb);
        } else {
            // Fallback for older responses (should rarely happen)
            if (verdictUpper.includes('TRUE')) {
                realProb = confidence;
                fakeProb = 100 - confidence;
            } else if (verdictUpper.includes('FALSE')) {
                fakeProb = confidence;
                realProb = 100 - confidence;
            } else {
                realProb = 50;
                fakeProb = 50;
            }
            uncertainProb = 0;
        }
        
        // Determine display class and icon
        const displayInfo = this.verdictDisplayMap[verdictUpper] || this.getDisplayInfoFromVerdict(verdictUpper);
        const verdictClass = displayInfo.class;
        const icon = this.getVerdictIcon(verdictUpper);
        
        // Confidence meter
        const confidenceColor = confidence >= 70 ? '#4CAF50' : 
                               (confidence >= 50 ? '#FF9800' : '#f44336');
        confidenceMeter.style.width = `${confidence}%`;
        confidenceMeter.style.backgroundColor = confidenceColor;
        confidenceValue.textContent = `${Math.round(confidence)}%`;
        
        // Explanation & method
        const explanation = result.explanation || result.reasoning || 'Analysis based on multiple verification methods.';
        const method = result.method || 'AI Pattern Detection';
        
        // Missing context
        const missingContext = result.missing_context || [];
        const contextHtml = missingContext.length ? `
            <div class="missing-context">
                <h4>⚠️ Missing Context:</h4>
                <ul>${missingContext.map(ctx => `<li>${ctx}</li>`).join('')}</ul>
            </div>` : '';
        
        // ===== Build probability bars HTML =====
        let probabilityBarsHtml = '';
        if (verdictUpper === 'OPINION') {
            // Only uncertainty bar for opinions
            probabilityBarsHtml = `
                <div class="probability-bars">
                    <div class="prob-bar-container">
                        <span class="prob-label">Uncertainty</span>
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill uncertain" style="width: 100%; background: #9E9E9E;"></div>
                        </div>
                        <span class="prob-value">100%</span>
                    </div>
                </div>
            `;
        } else {
            // Standard real/fake/uncertain bars
            probabilityBarsHtml = `
                <div class="probability-bars">
                    <div class="prob-bar-container">
                        <span class="prob-label">Real News Probability</span>
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill real" style="width: ${realProb}%; background: #4CAF50;"></div>
                        </div>
                        <span class="prob-value">${Math.round(realProb)}%</span>
                    </div>
                    <div class="prob-bar-container">
                        <span class="prob-label">Fake News Probability</span>
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill fake" style="width: ${fakeProb}%; background: #f44336;"></div>
                        </div>
                        <span class="prob-value">${Math.round(fakeProb)}%</span>
                    </div>
                    ${uncertainProb > 0 ? `
                    <div class="prob-bar-container">
                        <span class="prob-label">Uncertainty</span>
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill uncertain" style="width: ${uncertainProb}%; background: #9E9E9E;"></div>
                        </div>
                        <span class="prob-value">${Math.round(uncertainProb)}%</span>
                    </div>` : ''}
                </div>
            `;
        }
        
        // Build final HTML
        resultBox.innerHTML = `
            <div class="verification-result">
                <div class="result-category ${verdictClass}">
                    <i class="fas ${icon}"></i>
                    <h3>${displayLabel}</h3>
                    <div class="confidence-badge">${Math.round(confidence)}% CONFIDENCE</div>
                </div>
                
                ${probabilityBarsHtml}
                
                <div class="result-recommendation">
                    <h4>Analysis:</h4>
                    <p>${explanation}</p>
                </div>
                
                ${contextHtml}
                
                ${result.text_analysis ? this.renderTextAnalysis(result.text_analysis) : ''}
                
                <p class="result-method"><i class="fas fa-cogs"></i> Method: ${method}</p>
            </div>
        `;
    }
    
    // ==============================================
    // HELPER METHODS
    // ==============================================
    getDisplayLabel(verdict) {
        return this.verdictDisplayMap[verdict]?.label || 'Unknown';
    }
    
    getDisplayInfoFromVerdict(verdict) {
        const v = String(verdict).toLowerCase();
        if (v.includes('true') || v.includes('real')) return { class: 'verified', label: 'True' };
        if (v.includes('false') || v.includes('fake') || v.includes('mislead')) return { class: 'fake', label: 'Misleading' };
        if (v.includes('half') || v.includes('mixed')) return { class: 'suspicious', label: 'Mixed' };
        if (v.includes('suspicious')) return { class: 'suspicious', label: 'Suspicious' };
        if (v.includes('opinion')) return { class: 'opinion', label: 'Opinion' };
        return { class: 'unclassified', label: 'Unverified' };
    }
    
    getVerdictIcon(verdict) {
        const v = String(verdict).toLowerCase();
        if (v.includes('true') || v.includes('verified') || v.includes('real')) return 'fa-check-circle';
        if (v.includes('false') || v.includes('fake') || v.includes('mislead')) return 'fa-times-circle';
        if (v.includes('half') || v.includes('mixed') || v.includes('suspicious')) return 'fa-exclamation-triangle';
        if (v.includes('opinion')) return 'fa-comment-dots';
        return 'fa-question-circle';
    }
    
    renderTextAnalysis(textAnalysis) {
        if (!textAnalysis) return '';
        
        const indicators = [];
        if (textAnalysis.has_attribution) indicators.push('✅ Proper attribution');
        if (textAnalysis.has_research) indicators.push('✅ Research cited');
        if (textAnalysis.has_sensational) indicators.push('⚠️ Sensational language');
        if (textAnalysis.has_conspiracy) indicators.push('⚠️ Conspiracy references');
        
        if (indicators.length === 0) return '';
        
        return `
            <div class="text-analysis">
                <h4>Text Analysis:</h4>
                <ul>
                    ${indicators.map(i => `<li>${i}</li>`).join('')}
                </ul>
                <p>Real indicators: ${textAnalysis.real_indicators || 0}, Fake indicators: ${textAnalysis.fake_indicators || 0}</p>
            </div>
        `;
    }
    
    displayMockVerificationResult(title, summary) {
        const text = (title + ' ' + summary).toLowerCase();
        const fakeIndicators = ['fake', 'hoax', 'false', 'misleading', 'rumor', 'scam'];
        const sensationalIndicators = ['breaking', 'shocking', 'viral', 'exposed', 'secret'];
        
        const fakeCount = fakeIndicators.filter(word => text.includes(word)).length;
        const sensationalCount = sensationalIndicators.filter(word => text.includes(word)).length;
        
        let verdict = 'UNVERIFIABLE';
        let confidence = 50;
        
        if (fakeCount > 0) {
            verdict = 'LIKELY_FALSE';
            confidence = Math.max(20, 100 - (fakeCount * 15));
        } else if (sensationalCount > 2) {
            verdict = 'SUSPICIOUS';
            confidence = 40;
        }
        
        const result = {
            verdict: verdict,
            confidence: confidence,
            reasoning: `Demo analysis: ${fakeCount} suspicious indicators, ${sensationalCount} sensational words found.`,
            method: 'demo_analysis'
        };
        
        this.displayVerificationResult(result);
    }
    
    clearVerifierForm() {
        document.getElementById('verify-title').value = '';
        document.getElementById('verify-summary').value = '';
        document.getElementById('verify-link').value = '';
        document.getElementById('verify-source').value = '';
        document.getElementById('char-count').textContent = '0';
        document.getElementById('result-box').innerHTML = `
            <div class="empty-result">
                <i class="fas fa-chart-bar"></i>
                <p>Submit an article for AI-powered verification analysis</p>
            </div>
        `;
        document.getElementById('confidence-meter-fill').style.width = '0%';
        document.getElementById('confidence-value').textContent = '0%';
    }
    
    showArticleModal(article) {
        this.currentArticle = article;
        const modal = document.getElementById('article-modal');
        const categoryClass = article.category || 'unclassified';
        const categoryLabel = this.formatCategoryLabel(article.category);
        const date = this.formatDate(article.published);
        
        document.getElementById('modal-category').textContent = categoryLabel;
        document.getElementById('modal-category').className = `article-category ${categoryClass}`;
        document.getElementById('modal-source').textContent = article.source_name || 'Unknown';
        document.getElementById('modal-date').textContent = date;
        document.getElementById('modal-article-title').textContent = article.title || 'Untitled';
        document.getElementById('modal-summary').textContent = article.summary || 'No summary available.';
        document.getElementById('modal-link').href = article.link || '#';
        document.getElementById('modal-method').textContent = article.classification_method || 'Domain analysis';
        document.getElementById('modal-classification').textContent = categoryLabel;
        document.getElementById('modal-wordcount').textContent = article.word_count || 'Unknown';
        document.getElementById('modal-confidence').textContent = this.getConfidenceLevel(article.confidence);
        
        const linkBtn = document.getElementById('modal-link');
        linkBtn.style.display = article.link && article.link !== '#' ? 'flex' : 'none';
        
        modal.classList.add('active');
    }
    
    getConfidenceLevel(confidence) {
        if (confidence >= 70) return 'High';
        if (confidence >= 50) return 'Medium';
        return 'Low';
    }
    
    closeModal() {
        document.getElementById('article-modal').classList.remove('active');
        this.currentArticle = null;
    }
    
    copyArticleLink() {
        if (!this.currentArticle || !this.currentArticle.link) return;
        navigator.clipboard.writeText(this.currentArticle.link)
            .then(() => this.showToast('Link copied to clipboard', 'success'))
            .catch(() => this.showToast('Failed to copy link', 'error'));
    }
    
    toggleTheme() {
        const isDark = document.body.classList.toggle('dark-theme');
        localStorage.setItem('theme', isDark ? 'dark' : 'light');
        const themeBtn = document.getElementById('theme-toggle');
        themeBtn.innerHTML = isDark ? 
            '<i class="fas fa-sun"></i> Light Mode' : 
            '<i class="fas fa-moon"></i> Dark Mode';
    }
    
    useDemoMode() {
        console.log('Using demo mode');
        this.articles = [
            {
                id: 'demo_1',
                title: 'Study Shows Regular Exercise Improves Mental Health',
                summary: 'A comprehensive study confirms that regular physical activity significantly reduces symptoms of depression and anxiety.',
                source: 'https://medicalnews.com/study',
                source_name: 'Medical News',
                category: 'verified_news',
                classification_method: 'domain',
                published: new Date(Date.now() - 3600000).toISOString(),
                word_count: 150,
                link: '#',
                domain: 'medicalnews.com',
                confidence: 85,
                score: 0.85,
                verdict: 'TRUE'
            },
            {
                id: 'demo_2',
                title: 'BREAKING: Miracle Cure for All Diseases Discovered',
                summary: 'A secret research team claims to have found a universal cure. Experts urge caution.',
                source: 'https://sensationalnews.com/miracle-cure',
                source_name: 'Sensational News',
                category: 'suspicious',
                classification_method: 'sensational_language',
                published: new Date(Date.now() - 7200000).toISOString(),
                word_count: 120,
                link: '#',
                domain: 'sensationalnews.com',
                confidence: 30,
                score: 0.3,
                verdict: 'SUSPICIOUS'
            },
            {
                id: 'demo_3',
                title: 'COVID Vaccines Contain Microchips for Tracking',
                summary: 'Anonymous source claims COVID-19 vaccines contain tracking microchips.',
                source: 'https://conspiracyhub.com/vaccine-microchips',
                source_name: 'Conspiracy Hub',
                category: 'fake_news',
                classification_method: 'keywords',
                published: new Date(Date.now() - 10800000).toISOString(),
                word_count: 180,
                link: '#',
                domain: 'conspiracyhub.com',
                confidence: 25,
                score: 0.25,
                verdict: 'FALSE'
            },
            {
                id: 'demo_4',
                title: 'New Climate Policy Aims to Reduce Emissions by 50%',
                summary: 'Government announces ambitious new climate targets.',
                source: 'https://news18.com/climate-policy',
                source_name: 'News18',
                category: 'verified_news',
                classification_method: 'domain',
                published: new Date(Date.now() - 14400000).toISOString(),
                word_count: 200,
                link: '#',
                domain: 'news18.com',
                confidence: 90,
                score: 0.9,
                verdict: 'TRUE'
            }
        ];
        
        this.processArticles();
        this.filterArticles();
        this.updateStats();
        this.setStatus('Demo mode active - using sample data', false);
        this.showToast('Using demo data. Backend connection unavailable.', 'warning');
    }
    
    setStatus(message, isLoading) {
        const statusEl = document.getElementById('status');
        const loaderEl = document.getElementById('loader');
        statusEl.textContent = message;
        loaderEl.style.display = isLoading ? 'flex' : 'none';
        statusEl.style.display = isLoading ? 'none' : 'block';
    }
    
    showToast(message, type = 'info') {
        const toast = document.getElementById('toast');
        toast.textContent = message;
        toast.className = 'toast show ' + type;
        setTimeout(() => { toast.classList.remove('show'); }, 3000);
    }
    
    startAutoRefresh() {
        if (this.autoRefreshInterval) clearInterval(this.autoRefreshInterval);
        this.autoRefreshInterval = setInterval(() => {
            if (!this.isLoading) this.loadArticles();
        }, 30000);
    }
}

// Initialize the application
document.addEventListener('DOMContentLoaded', () => {
    console.log('DOM loaded, initializing RealityCheckApp (Updated Version)...');
    window.app = new RealityCheckApp();
});