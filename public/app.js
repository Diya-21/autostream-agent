const chatForm = document.getElementById('chat-form');
const userInput = document.getElementById('user-input');
const chatMessages = document.getElementById('chat-messages');
const typingIndicator = document.getElementById('typing-indicator');
const intentBadge = document.getElementById('intent-badge');
const progressFill = document.getElementById('progress-fill');
const statusText = document.getElementById('status-text');

let sessionId = null;

// Handle Intent Colors
const intentStyles = {
    "greeting": { text: "GREETING", color: "#3b82f6", bg: "rgba(59, 130, 246, 0.2)" },
    "inquiry": { text: "INQUIRY", color: "#f59e0b", bg: "rgba(245, 158, 11, 0.2)" },
    "high_intent": { text: "HIGH INTENT", color: "#ef4444", bg: "rgba(239, 68, 68, 0.2)" },
    "unknown": { text: "AWAITING INPUT", color: "#94a3b8", bg: "rgba(255,255,255,0.1)" }
};

// UI Updaters
function updateMetrics(fields, captured) {
    let collectedCount = 0;
    
    ['name', 'email', 'platform'].forEach(field => {
        const el = document.getElementById(`metric-${field}`).querySelector('.status');
        if (fields[field]) {
            el.textContent = fields[field];
            el.className = 'status captured';
            collectedCount++;
        } else {
            el.textContent = 'Pending';
            el.className = 'status missing';
        }
    });

    const progress = (collectedCount / 3) * 100;
    progressFill.style.width = `${progress}%`;

    if (captured) {
        statusText.textContent = 'Lead Captured! 🎉';
        statusText.style.color = '#10b981';
        progressFill.style.background = '#10b981';
    } else if (collectedCount > 0) {
        statusText.textContent = `Gathering Details (${Math.round(progress)}%)`;
    }
}

function updateIntent(intentId) {
    const style = intentStyles[intentId] || intentStyles.unknown;
    intentBadge.textContent = style.text;
    intentBadge.style.color = style.color;
    intentBadge.style.background = style.bg;
    
    if (intentId === 'high_intent') {
        intentBadge.style.boxShadow = `0 0 15px ${style.bg}`;
    } else {
        intentBadge.style.boxShadow = 'none';
    }
}

function appendMessage(sender, text) {
    const div = document.createElement('div');
    div.className = `message ${sender} slide-in`;
    
    const icon = sender === 'user' ? 'fa-user' : 'fa-robot';
    
    // Parse markdown if agent
    const content = sender === 'agent' ? marked.parse(text) : text;

    div.innerHTML = `
        <div class="avatar"><i class="fa-solid ${icon}"></i></div>
        <div class="bubble">${content}</div>
    `;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Event Listeners
chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const msg = userInput.value.trim();
    if (!msg) return;

    // Send user message UI
    appendMessage('user', msg);
    userInput.value = '';
    
    // UI Loading
    typingIndicator.classList.remove('hidden');
    chatMessages.scrollTop = chatMessages.scrollHeight;

    try {
        const res = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: msg, session_id: sessionId })
        });
        
        const data = await res.json();
        
        // Save session
        sessionId = data.session_id;

        // Hide loading
        typingIndicator.classList.add('hidden');
        
        // Render Agent Msg
        appendMessage('agent', data.response);

        // Update Sidebars
        updateIntent(data.intent);
        updateMetrics(data.collected_fields, data.lead_captured);

    } catch (err) {
        console.error(err);
        typingIndicator.classList.add('hidden');
        appendMessage('agent', 'Error connecting to the agent. Please check the backend.');
    }
});

document.getElementById('reset-btn').addEventListener('click', () => {
    location.reload();
});
