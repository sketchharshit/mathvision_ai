const chatContainer = document.getElementById("chat-container");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const imageBtn = document.getElementById("image-btn");
const imageInput = document.getElementById("image-input");
const emptyState = document.getElementById("empty-state");

function removeEmptyState() {
  if (emptyState) emptyState.remove();
}

function scrollToBottom() {
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

function addUserBubble(text, imageUrl) {
  removeEmptyState();
  const row = document.createElement("div");
  row.className = "bubble-row user";
  const bubble = document.createElement("div");
  bubble.className = "bubble user";
  if (imageUrl) {
    const img = document.createElement("img");
    img.src = imageUrl;
    img.className = "thumb";
    bubble.appendChild(img);
  }
  if (text) {
    const p = document.createElement("div");
    p.textContent = text;
    bubble.appendChild(p);
  }
  row.appendChild(bubble);
  chatContainer.appendChild(row);
  scrollToBottom();
}

function addTypingBubble() {
  const row = document.createElement("div");
  row.className = "bubble-row agent";
  row.id = "typing-row";
  const bubble = document.createElement("div");
  bubble.className = "bubble agent";
  bubble.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';
  row.appendChild(bubble);
  chatContainer.appendChild(row);
  scrollToBottom();
}

function removeTypingBubble() {
  const row = document.getElementById("typing-row");
  if (row) row.remove();
}

function addAgentBubble(result, ocrText) {
  removeEmptyState();
  const row = document.createElement("div");
  row.className = "bubble-row agent";
  const bubble = document.createElement("div");
  bubble.className = "bubble agent";

  let html = "";
  if (result.problem_type) {
    html += `<span class="problem-type-tag">${escapeHtml(result.problem_type)}</span><br>`;
  }
  if (ocrText) {
    html += `<div class="ocr-note">Read from image: "${escapeHtml(ocrText)}"</div>`;
  }
  if (result.error) {
    html += `<div class="error-box">${escapeHtml(result.error)}</div>`;
  } else {
    if (result.steps && result.steps.length) {
      html += '<ul class="steps-list">';
      for (const step of result.steps) {
        html += `<li>${escapeHtml(step)}</li>`;
      }
      html += "</ul>";
    }
    html += `<div class="final-answer-box">${escapeHtml(result.final_answer)}</div>`;
  }
  bubble.innerHTML = html;
  row.appendChild(bubble);
  chatContainer.appendChild(row);
  scrollToBottom();
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

async function askQuestion() {
  const question = questionInput.value.trim();
  if (!question) return;
  addUserBubble(question, null);
  questionInput.value = "";
  autoResize();
  addTypingBubble();

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    removeTypingBubble();
    addAgentBubble(data, null);
  } catch (err) {
    removeTypingBubble();
    addAgentBubble({ error: "Network error — is the server running?" }, null);
  }
}

async function uploadImage(file) {
  const imageUrl = URL.createObjectURL(file);
  addUserBubble(null, imageUrl);
  addTypingBubble();

  const formData = new FormData();
  formData.append("image", file);

  try {
    const res = await fetch("/upload", { method: "POST", body: formData });
    const data = await res.json();
    removeTypingBubble();
    addAgentBubble(data, data.ocr_extracted_text);
  } catch (err) {
    removeTypingBubble();
    addAgentBubble({ error: "Network error — is the server running?" }, null);
  }
}

function autoResize() {
  questionInput.style.height = "auto";
  questionInput.style.height = Math.min(questionInput.scrollHeight, 120) + "px";
}

sendBtn.addEventListener("click", askQuestion);
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    askQuestion();
  }
});
questionInput.addEventListener("input", autoResize);

imageBtn.addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", () => {
  if (imageInput.files && imageInput.files[0]) {
    uploadImage(imageInput.files[0]);
    imageInput.value = "";
  }
});