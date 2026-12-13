// HTML elements
const status = document.getElementById("status");
const state = document.getElementById("state");
const wakeword = document.getElementById("wakeword");
const tools = document.getElementById("tools"); // This is the tools container
const modelfile = document.getElementById("modelfile"); // This is the modelfile container
const toolsTitle = "Bianca's Tools";

const logsContainer = document.getElementById("logs-container");

// Fetch data
async function fetchState() {
  console.log("State");
  try {
    const response = await fetch("/api/state");
    if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
    const data = await response.json();

    // Assign data to HTML elements
    status.textContent = "Bianca is " + data.status;
    state.textContent = "Current state: " + data.state;
    wakeword.textContent = "Active wakeword: " + data.wakeword;

    // Clear Tools
    let toolsHtmlText = `<h2>${toolsTitle}</h2>`;
    data.tools.forEach((tool) => {
      toolsHtmlText += `<p>${tool.name}: ${tool.status}</p>`;
    });

    tools.innerHTML = toolsHtmlText;
  } catch (error) {
    console.error("Error fetching: ", error);
  }
}

// Fetch logs
async function fetchLogs() {
  console.log("Logs");
  try {
    const response = await fetch("/api/logs");
    if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
    data = await response.text();

    // Display logs
    let logsHtmlText = "";
    let logsArr = data.split("\n");
    logsArr.map((log) => {
      logsHtmlText += `<p class="log-entry">${log}</p>`;
    });
    logsContainer.innerHTML = logsHtmlText;
  } catch (error) {
    console.error("Error fetching logs: ", error);
  }
}

// Fetch modelfile
async function fetchModelFile() {
  console.log("Model File");
  try {
    const response = await fetch("/api/modelfile");
    if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
    data = await response.text();

    // Display modelfile
    let modelfileHtmlText = "";
    let modelfileArr = data.split("\n");
    modelfileArr.map((line) => {
      modelfileHtmlText += `<p class="log-entry">${line}</p>`;
    });
    modelfile.innerHTML = modelfileHtmlText;
  } catch (error) {
    console.error("Error fetching modelfile: ", error);
  }
}

// Event-driven updates using Server-Sent Events (SSE)
function startLiveUpdates() {
  const events = new EventSource("/events");

  events.onopen = () => {
    // Sync once on connect/reconnect in case an update happened while disconnected
    fetchState();
    fetchLogs();
    fetchModelFile();
  };

  events.onmessage = () => {
    // Any message from /events means state/logs changed -> fetch them again
    fetchState();
    fetchLogs();
  };

  events.onerror = () => {
    // Browser automatically attempts to reconnect EventSource
  };
}

startLiveUpdates();
