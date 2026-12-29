const form = document.querySelector("#enrich-form");
const input = document.querySelector("#website-url");
const accessCode = document.querySelector("#access-code");
const submitButton = document.querySelector("#submit-button");
const formMessage = document.querySelector("#form-message");
const resultSection = document.querySelector("#result-section");
const resultDomain = document.querySelector("#result-domain");
const resultStatus = document.querySelector("#result-status");
const jsonOutput = document.querySelector("#json-output code");
const jsonSize = document.querySelector("#json-size");
const copyButton = document.querySelector("#copy-button");
const downloadButton = document.querySelector("#download-button");

let latestReport = null;

function highlightJson(json) {
  const escaped = json.replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);

  return escaped.replace(
    /("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"\s*:)|("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*")|\b(true|false)\b|\b(null)\b|(-?\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?)/g,
    (match, key, string, boolean, nil, number) => {
      if (key) return `<span class="json-key">${key}</span>`;
      if (string) return `<span class="json-string">${string}</span>`;
      if (boolean) return `<span class="json-boolean">${boolean}</span>`;
      if (nil) return `<span class="json-null">${nil}</span>`;
      if (number) return `<span class="json-number">${number}</span>`;
      return match;
    },
  );
}

function setLoading(loading) {
  submitButton.disabled = loading;
  submitButton.querySelector(".button-label").textContent = loading ? "Enriching…" : "Enrich website";
  formMessage.textContent = loading
    ? "Reading public pages and preparing your structured result…"
    : "We’ll scan public pages only and respect site access rules.";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setLoading(true);
  resultSection.hidden = true;

  try {
    const headers = { "Content-Type": "application/json" };
    if (accessCode.value) headers.Authorization = `Bearer ${accessCode.value}`;
    const response = await fetch("/api/enrich", {
      method: "POST",
      headers,
      body: JSON.stringify({ url: input.value.trim() }),
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.error || "Could not enrich this website.");
    }

    latestReport = payload;
    const firstResult = payload.results?.[0];
    resultDomain.textContent = firstResult ? `· ${firstResult.company_domain}` : "";
    resultStatus.textContent = firstResult?.status || "complete";
    resultStatus.dataset.status = firstResult?.status || "success";
    const formatted = JSON.stringify(payload, null, 2);
    jsonOutput.innerHTML = highlightJson(formatted);
    jsonSize.textContent = `${new Blob([formatted]).size.toLocaleString()} bytes`;
    resultSection.hidden = false;
    formMessage.textContent = "Your result is ready below.";
    resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    formMessage.textContent = error instanceof Error ? error.message : "Something went wrong. Please try again.";
  } finally {
    setLoading(false);
  }
});

copyButton.addEventListener("click", async () => {
  if (!latestReport) return;
  try {
    await navigator.clipboard.writeText(JSON.stringify(latestReport, null, 2));
    copyButton.textContent = "Copied";
    window.setTimeout(() => { copyButton.textContent = "Copy"; }, 1600);
  } catch {
    copyButton.textContent = "Copy unavailable";
    window.setTimeout(() => { copyButton.textContent = "Copy"; }, 1800);
  }
});

downloadButton.addEventListener("click", () => {
  if (!latestReport) return;
  const blob = new Blob([JSON.stringify(latestReport, null, 2)], { type: "application/json" });
  const downloadUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = downloadUrl;
  link.download = "enrichment-result.json";
  link.click();
  URL.revokeObjectURL(downloadUrl);
});
