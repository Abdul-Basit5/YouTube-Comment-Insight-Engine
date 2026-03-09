document.addEventListener('DOMContentLoaded', () => {
    const analyzeForm = document.getElementById('analyze-form');
    const analyzeBtn = document.getElementById('analyze-btn');
    const loadingSection = document.getElementById('loading-section');
    const resultsSection = document.getElementById('results-section');
    const errorSection = document.getElementById('error-section');

    // Stats elements
    const valPositive = document.getElementById('val-positive');
    const valNeutral = document.getElementById('val-neutral');
    const valNegative = document.getElementById('val-negative');

    // Charts
    const pieChart = document.getElementById('pie-chart');
    const wordCloud = document.getElementById('word-cloud');

    analyzeForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const urlInput = document.getElementById('youtube-url').value;
        if (!urlInput) return;

        // Reset UI
        errorSection.classList.add('hidden');
        resultsSection.classList.add('hidden');
        loadingSection.classList.remove('hidden');
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i><span>Wait...</span>';

        try {
            // Step 1: Analyze URL
            const response = await fetch('/analyze_url', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ url: urlInput })
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.error || 'Failed to analyze URL');
            }

            const data = await response.json();
            const { sentiment_counts, comments } = data;

            // Update stats
            const total = sentiment_counts['1'] + sentiment_counts['0'] + sentiment_counts['-1'];
            if (total > 0) {
                valPositive.textContent = Math.round((sentiment_counts['1'] / total) * 100) + '%';
                valNeutral.textContent = Math.round((sentiment_counts['0'] / total) * 100) + '%';
                valNegative.textContent = Math.round((sentiment_counts['-1'] / total) * 100) + '%';
            }

            // Prepare payloads for images
            const commentsText = comments.map(c => c.comment);
            const sentimentData = comments.map(c => ({
                sentiment: c.sentiment,
                timestamp: c.timestamp
            }));

            // Fetch images concurrently
            const [pieRes, wordRes] = await Promise.all([
                fetch('/generate_chart', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ sentiment_counts })
                }),
                fetch('/generate_wordcloud', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ comments: commentsText })
                })
            ]);

            // Set Image blobs
            if (pieRes.ok) pieChart.src = URL.createObjectURL(await pieRes.blob());
            if (wordRes.ok) wordCloud.src = URL.createObjectURL(await wordRes.blob());

            // Show results
            loadingSection.classList.add('hidden');
            resultsSection.classList.remove('hidden');

            // Scroll to results seamlessly
            setTimeout(() => {
                resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }, 100);

        } catch (error) {
            console.error('Analysis error:', error);
            loadingSection.classList.add('hidden');
            errorSection.classList.remove('hidden');
            document.getElementById('error-message').textContent = error.message;
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = '<span>Analyze</span><i class="fas fa-bolt"></i>';
        }
    });
});
