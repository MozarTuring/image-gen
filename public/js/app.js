// State management
let currentImageUrl = null;
let currentPrompt = null;
let generationStartTime = null;
let progressInterval = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    initializeEventListeners();
    loadHistory();
    updateRangeValues();
});

// Initialize all event listeners
function initializeEventListeners() {
    // Form submission
    document.getElementById('generateForm').addEventListener('submit', handleGenerate);
    
    // Example buttons
    document.querySelectorAll('.example-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.getElementById('prompt').value = btn.dataset.prompt;
        });
    });
    
    // Range inputs
    document.getElementById('steps').addEventListener('input', updateRangeValues);
    document.getElementById('guidance_scale').addEventListener('input', updateRangeValues);
    
    // Image actions
    document.getElementById('downloadBtn').addEventListener('click', downloadImage);
    document.getElementById('copyPromptBtn').addEventListener('click', copyPrompt);
    
    // History refresh
    document.getElementById('refreshHistory').addEventListener('click', loadHistory);
}

// Update range input display values
function updateRangeValues() {
    const steps = document.getElementById('steps').value;
    const guidance = document.getElementById('guidance_scale').value;
    
    document.getElementById('stepsValue').textContent = steps;
    document.getElementById('guidanceValue').textContent = guidance;
}

// Poll for generation progress
async function pollProgress(jobId) {
    try {
        const response = await fetch(`/progress/${jobId}`);
        if (!response.ok) {
            return null;
        }
        return await response.json();
    } catch (error) {
        console.error('Progress polling error:', error);
        return null;
    }
}

// Update progress display
function updateProgressDisplay(progress) {
    const progressBar = document.getElementById('progressBar');
    const progressFill = document.getElementById('progressFill');
    const progressText = document.getElementById('progressText');
    const progressTime = document.getElementById('progressTime');
    
    if (!progress) {
        progressBar.style.display = 'none';
        return;
    }
    
    progressBar.style.display = 'block';
    progressFill.style.width = `${progress.progress}%`;
    progressText.textContent = progress.status;
    
    if (progress.remaining > 0) {
        progressTime.textContent = `~${Math.ceil(progress.remaining)}s remaining`;
    } else {
        progressTime.textContent = 'Finishing up...';
    }
}

// Handle image generation
async function handleGenerate(e) {
    e.preventDefault();
    
    const btn = document.getElementById('generateBtn');
    const btnText = btn.querySelector('.btn-text');
    const btnLoader = btn.querySelector('.btn-loader');
    
    // Get form data
    const formData = {
        prompt: document.getElementById('prompt').value.trim(),
        width: parseInt(document.getElementById('width').value),
        height: parseInt(document.getElementById('height').value),
        steps: parseInt(document.getElementById('steps').value),
        guidance_scale: parseFloat(document.getElementById('guidance_scale').value),
        model: "flux-schnell"
    };
    
    // Optional fields
    const seed = document.getElementById('seed').value;
    if (seed) {
        formData.seed = parseInt(seed);
    }
    
    const negativePrompt = document.getElementById('negative_prompt').value.trim();
    if (negativePrompt) {
        formData.negative_prompt = negativePrompt;
    }
    
    // Validate
    if (!formData.prompt) {
        showStatus('Please enter a prompt', 'error');
        return;
    }
    
    // Update UI
    btn.disabled = true;
    btnText.style.display = 'none';
    btnLoader.style.display = 'flex';
    
    currentPrompt = formData.prompt;
    generationStartTime = Date.now();
    
    // Clear any existing progress interval
    if (progressInterval) {
        clearInterval(progressInterval);
    }
    
    // Fetch empirical time estimate before starting
    let estimatedDuration = 20; // Default fallback
    try {
        const estimateResponse = await fetch(`/estimate?width=${formData.width}&height=${formData.height}&steps=${formData.steps}`);
        if (estimateResponse.ok) {
            const estimateData = await estimateResponse.json();
            estimatedDuration = estimateData.estimated_seconds;
            console.log(`📊 Estimate: ${estimatedDuration}s (based on ${estimateData.history_count} recent: [${estimateData.recent_times.join(', ')}])`);
        }
    } catch (e) {
        console.warn('Could not fetch estimate, using default');
    }
    
    showStatus(`Generating image... Estimated time: ~${Math.ceil(estimatedDuration)}s`, 'info');
    updateProgressDisplay({ progress: 0, status: 'starting', remaining: estimatedDuration });
    
    try {
        // Call API (non-blocking)
        const generatePromise = fetch('/generate', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        // Wait a bit for job to start
        await new Promise(resolve => setTimeout(resolve, 200));
        
        // Start polling for progress (100ms for smooth updates)
        
        progressInterval = setInterval(async () => {
            // We don't have jobId yet, so we'll need to extract it from the response
            // For now, show a basic progress indicator based on elapsed time
            const elapsed = (Date.now() - generationStartTime) / 1000;
            
            // Use a more realistic progress curve (slower at start, faster in middle)
            // Progress formula: sigmoid-like curve that never quite reaches 100%
            const progress = Math.min(90, 100 * (1 - Math.exp(-elapsed / (estimatedDuration * 0.4))));
            
            updateProgressDisplay({
                progress: progress,
                status: 'generating',
                remaining: Math.max(0, estimatedDuration - elapsed)
            });
        }, 100);
        
        // Wait for generation to complete
        const response = await generatePromise;
        
        // Stop progress polling
        clearInterval(progressInterval);
        progressInterval = null;
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Generation failed');
        }
        
        const result = await response.json();
        
        // Calculate generation time
        const generationTime = result.generation_time || ((Date.now() - generationStartTime) / 1000).toFixed(2);
        
        // Show complete progress
        updateProgressDisplay({ progress: 100, status: 'complete', remaining: 0 });
        
        // Display image
        displayImage(result, generationTime);
        
        // Show success
        showStatus(`Image generated successfully in ${generationTime}s!`, 'success');
        
        // Hide progress after 2 seconds
        setTimeout(() => updateProgressDisplay(null), 2000);
        
        // Refresh history
        setTimeout(loadHistory, 500);
        
    } catch (error) {
        console.error('Generation error:', error);
        showStatus(`Error: ${error.message}`, 'error');
        updateProgressDisplay(null);
        clearInterval(progressInterval);
        progressInterval = null;
    } finally {
        // Reset button
        btn.disabled = false;
        btnText.style.display = 'inline';
        btnLoader.style.display = 'none';
    }
}

// Display generated image
function displayImage(result, generationTime) {
    const imageDisplay = document.getElementById('imageDisplay');
    const imageInfo = document.getElementById('imageInfo');
    const imageActions = document.getElementById('imageActions');
    
    // Store current image URL
    currentImageUrl = result.image_url;
    
    // Create image element
    const img = document.createElement('img');
    img.src = result.image_url;
    img.alt = 'Generated image';
    img.onload = () => {
        imageDisplay.innerHTML = '';
        imageDisplay.appendChild(img);
    };
    img.onerror = () => {
        showStatus('Error loading image', 'error');
    };
    
    // Update info
    document.getElementById('infoSeed').textContent = result.seed;
    document.getElementById('infoSize').textContent = `${result.width}x${result.height}`;
    document.getElementById('infoSteps').textContent = result.steps;
    document.getElementById('infoTime').textContent = `${generationTime}s`;
    
    // Show info and actions
    imageInfo.style.display = 'block';
    imageActions.style.display = 'flex';
}

// Download image
function downloadImage() {
    if (!currentImageUrl) return;
    
    const link = document.createElement('a');
    link.href = currentImageUrl;
    link.download = currentImageUrl.split('/').pop();
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    
    showStatus('Image downloaded!', 'success');
}

// Copy prompt to clipboard
async function copyPrompt() {
    if (!currentPrompt) return;
    
    try {
        await navigator.clipboard.writeText(currentPrompt);
        showStatus('Prompt copied to clipboard!', 'success');
    } catch (error) {
        showStatus('Failed to copy prompt', 'error');
    }
}

// Load generation history
async function loadHistory() {
    const historyGrid = document.getElementById('historyGrid');
    
    try {
        const response = await fetch('/outputs');
        
        if (!response.ok) {
            throw new Error('Failed to load history');
        }
        
        const data = await response.json();
        
        if (data.files.length === 0) {
            historyGrid.innerHTML = '<p class="history-empty">No images generated yet</p>';
            return;
        }
        
        // Clear grid
        historyGrid.innerHTML = '';
        
        // Add images
        data.files.forEach(file => {
            const item = document.createElement('div');
            item.className = 'history-item';
            item.onclick = () => loadHistoryImage(file.url);
            
            const img = document.createElement('img');
            img.src = file.url;
            img.alt = file.filename;
            img.loading = 'lazy';
            
            item.appendChild(img);
            historyGrid.appendChild(item);
        });
        
    } catch (error) {
        console.error('Error loading history:', error);
        historyGrid.innerHTML = '<p class="history-empty">Error loading history</p>';
    }
}

// Load image from history
function loadHistoryImage(url) {
    const imageDisplay = document.getElementById('imageDisplay');
    const imageInfo = document.getElementById('imageInfo');
    const imageActions = document.getElementById('imageActions');
    
    currentImageUrl = url;
    
    const img = document.createElement('img');
    img.src = url;
    img.alt = 'Historical image';
    
    img.onload = () => {
        imageDisplay.innerHTML = '';
        imageDisplay.appendChild(img);
        
        // Show actions but hide detailed info (we don't have it for historical images)
        imageInfo.style.display = 'none';
        imageActions.style.display = 'flex';
    };
    
    // Scroll to image
    imageDisplay.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// Show status message
function showStatus(message, type = 'info') {
    const statusEl = document.getElementById('statusMessage');
    
    statusEl.textContent = message;
    statusEl.className = `status-message ${type}`;
    statusEl.style.display = 'block';
    
    // Auto-hide after 5 seconds
    setTimeout(() => {
        statusEl.style.display = 'none';
    }, 5000);
}

// Keyboard shortcuts
document.addEventListener('keydown', (e) => {
    // Ctrl/Cmd + Enter to generate
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        document.getElementById('generateForm').dispatchEvent(new Event('submit'));
    }
    
    // Ctrl/Cmd + D to download
    if ((e.ctrlKey || e.metaKey) && e.key === 'd') {
        e.preventDefault();
        if (currentImageUrl) {
            downloadImage();
        }
    }
});

// Check API health on load
async function checkHealth() {
    try {
        const response = await fetch('/health');
        const data = await response.json();
        
        if (data.status === 'healthy') {
            console.log('✅ Image generation service is healthy');
            console.log(`Model: ${data.model}, Loaded: ${data.model_loaded}, Device: ${data.device}`);
        }
    } catch (error) {
        console.warn('⚠️ Could not reach image generation service');
    }
}

// Check health on load
checkHealth();

