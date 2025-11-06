import * as webllm from "https://esm.run/@mlc-ai/web-llm";

/*************** GLOBAL STATE ***************/
let engine = null;
let isInitialized = false;

const messages = [
  { role: "system", content: "You are TuitionAI, a friendly Gujarati tutor." },
];

const availableModels = webllm.prebuiltAppConfig.model_list.map((m) => m.model_id);
let selectedModel = "Llama-3.1-8B-Instruct-q4f32_1-1k";

/*************** INITIALIZATION ***************/
function updateEngineInitProgressCallback(report) {
  console.log("initialize", report.progress);
  document.getElementById("download-status").textContent = report.text;
}

async function initializeWebLLMEngine() {
  if (isInitialized) return;
  document.getElementById("download-status").textContent = "Loading model...";
  selectedModel = document.getElementById("model-selection").value;
  const config = { temperature: 0.9, top_p: 0.9 };

  engine = new webllm.MLCEngine();
  engine.setInitProgressCallback(updateEngineInitProgressCallback);
  await engine.reload(selectedModel, config);
  console.log("✅ Model loaded once and cached in GPU.");

  // Prewarm engine
  await engine.chat.completions.create({
    messages: [{ role: "user", content: "hello" }],
  });

  isInitialized = true;
  document.getElementById("download-status").textContent = "✅ Ready to chat!";
  document.getElementById("send").disabled = false;
}

/*************** STREAMING CHAT ***************/
async function streamingGenerating(messages, onUpdate, onFinish, onError) {
  try {
    let curMessage = "";
    let usage;
    const completion = await engine.chat.completions.create({
      stream: true,
      messages,
      stream_options: { include_usage: true },
    });
    for await (const chunk of completion) {
      const curDelta = chunk.choices[0]?.delta?.content;
      if (curDelta) curMessage += curDelta;
      if (chunk.usage) usage = chunk.usage;
      onUpdate(curMessage);
    }
    const finalMessage = await engine.getMessage();
    onFinish(finalMessage, usage);
  } catch (err) {
    onError(err);
  }
}

/*************** CHAT UI LOGIC ***************/
function onMessageSend() {
  if (!isInitialized) {
    alert("Model still loading...");
    return;
  }

  const input = document.getElementById("user-input").value.trim();
  if (!input.length) return;

  const message = { role: "user", content: input };
  messages.push(message);
  appendMessage(message);

  document.getElementById("user-input").value = "";
  document.getElementById("send").disabled = true;
  document.getElementById("user-input").placeholder = "Generating...";

  const aiMessage = { role: "assistant", content: "..." };
  appendMessage(aiMessage);

  const onFinishGenerating = (finalMessage, usage) => {
    updateLastMessage(finalMessage);
    document.getElementById("send").disabled = false;
    document.getElementById("chat-stats").textContent =
      `Tokens used: ${usage.prompt_tokens + usage.completion_tokens} | ` +
      `Speed: ${usage.extra.decode_tokens_per_s.toFixed(2)} tok/s`;
  };

  streamingGenerating(messages, updateLastMessage, onFinishGenerating, console.error);
}

function appendMessage(message) {
  const chatBox = document.getElementById("chat-box");
  const container = document.createElement("div");
  container.classList.add("message-container", message.role);
  const newMessage = document.createElement("div");
  newMessage.classList.add("message");
  newMessage.textContent = message.content;
  container.appendChild(newMessage);
  chatBox.appendChild(container);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function updateLastMessage(content) {
  const chatBox = document.getElementById("chat-box");
  const messagesDom = chatBox.querySelectorAll(".message-container");
  const lastMsg = messagesDom[messagesDom.length - 1].querySelector(".message");
  lastMsg.textContent = content;
}

/*************** UI BINDINGS ***************/
availableModels.forEach((modelId) => {
  const option = document.createElement("option");
  option.value = modelId;
  option.textContent = modelId;
  document.getElementById("model-selection").appendChild(option);
});
document.getElementById("model-selection").value = selectedModel;

document.getElementById("download").addEventListener("click", async () => {
  await initializeWebLLMEngine();
});

document.getElementById("send").addEventListener("click", onMessageSend);

document.addEventListener("DOMContentLoaded", async () => {
  // optional: auto-load a smaller model if desired
  await initializeWebLLMEngine();
});
