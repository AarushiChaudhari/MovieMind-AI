/* ── Config ───────────────────────────────────────────────────── */
const API = "http://localhost:5000/api";

/* ── State ────────────────────────────────────────────────────── */
let currentUser    = null;
let currentTab     = "text";
let selectedFile   = null;
let selectedMovie  = null;
let allMovies      = [];
let activeGenre    = "All";
let sessionPos     = 0;
let sessionNeg     = 0;
let sentimentChart = null;
let metricsChart   = null;
let searchTimer    = null;

/* ══════════════════════════════════════════════════════════════
   AUTH
══════════════════════════════════════════════════════════════ */
function switchAuthTab(tab) {
  document.getElementById("tabLogin").classList.toggle("active",  tab === "login");
  document.getElementById("tabSignup").classList.toggle("active", tab === "signup");
  document.getElementById("loginForm").classList.toggle("active",  tab === "login");
  document.getElementById("signupForm").classList.toggle("active", tab === "signup");
}

async function handleLogin(e) {
  e.preventDefault();
  const username = document.getElementById("loginUser").value.trim();
  const password = document.getElementById("loginPass").value.trim();
  const errEl    = document.getElementById("loginError");
  const btn      = document.getElementById("loginBtn");
  errEl.classList.add("hidden");
  btn.disabled = true; btn.textContent = "Logging in…";

  try {
    const res  = await fetch(`${API}/auth/login`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json();
    if (!res.ok) {
      errEl.textContent = data.error; errEl.classList.remove("hidden");
    } else { loginSuccess(data.username); return; }
  } catch {
    errEl.textContent = "Cannot connect to server. Make sure Flask is running on port 5000.";
    errEl.classList.remove("hidden");
  }
  btn.disabled = false; btn.textContent = "Login";
}

async function handleSignup(e) {
  e.preventDefault();
  const username = document.getElementById("signupUser").value.trim();
  const email    = document.getElementById("signupEmail").value.trim();
  const password = document.getElementById("signupPass").value.trim();
  const errEl    = document.getElementById("signupError");
  const okEl     = document.getElementById("signupSuccess");
  const btn      = document.getElementById("signupBtn");
  errEl.classList.add("hidden"); okEl.classList.add("hidden");
  btn.disabled = true; btn.textContent = "Creating…";

  try {
    const res  = await fetch(`${API}/auth/signup`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, email, password }),
    });
    const data = await res.json();
    if (!res.ok) {
      errEl.textContent = data.error; errEl.classList.remove("hidden");
      btn.disabled = false; btn.textContent = "Create Account";
    } else {
      okEl.textContent = "✅ Account created! Logging you in…";
      okEl.classList.remove("hidden");
      setTimeout(() => loginSuccess(username), 900);
    }
  } catch {
    errEl.textContent = "Cannot connect to server.";
    errEl.classList.remove("hidden");
    btn.disabled = false; btn.textContent = "Create Account";
  }
}

function loginSuccess(username) {
  currentUser = username;
  document.getElementById("headerUsername").textContent = username;
  document.getElementById("userAvatar").textContent = username[0].toUpperCase();
  document.getElementById("authScreen").classList.remove("active");
  document.getElementById("appScreen").classList.add("active");
  document.getElementById("loginError").classList.add("hidden");
  document.getElementById("loginPass").value = "";
  loadModelInfo();
  loadMovies();
}

async function loadModelInfo() {
  try {
    const res  = await fetch(`${API}/model-info`);
    const data = await res.json();
    if (data.ready) {
      const cnnAcc = pct(data.cnn_metrics.accuracy);
      const rnnAcc = pct(data.rnn_metrics.accuracy);
      document.getElementById("modelName").textContent =
        `${data.best_model} ✓`;
      document.getElementById("modelAccuracy").textContent =
        `CNN ${cnnAcc} · RNN ${rnnAcc}`;
    } else {
      document.getElementById("modelName").textContent     = "Not trained";
      document.getElementById("modelAccuracy").textContent = "Run model_trainer.py";
    }
  } catch {
    document.getElementById("modelName").textContent     = "—";
    document.getElementById("modelAccuracy").textContent = "—";
  }
}

function logout() {
  currentUser = null; selectedMovie = null; allMovies = [];
  sessionPos = 0; sessionNeg = 0; activeGenre = "All";
  document.getElementById("appScreen").classList.remove("active");
  document.getElementById("authScreen").classList.add("active");
  document.getElementById("loginUser").value = "";
  document.getElementById("loginPass").value = "";
  document.getElementById("resultsSection").classList.add("hidden");
  document.getElementById("alertBanner").classList.add("hidden");
  document.getElementById("selectedBanner").classList.add("hidden");
}

/* ══════════════════════════════════════════════════════════════
   MOVIES
══════════════════════════════════════════════════════════════ */
async function loadMovies() {
  try {
    const res  = await fetch(`${API}/movies/search?q=`);
    const data = await res.json();
    allMovies  = data.results || [];
    buildGenrePills();
    renderMovieList();
  } catch { /* server not ready */ }
}

function buildGenrePills() {
  const genres = ["All", ...new Set(allMovies.map(m => m.genre))].sort();
  const el = document.getElementById("genrePills");
  el.innerHTML = genres.map(g =>
    `<span class="gpill ${g === activeGenre ? 'active' : ''}" onclick="filterGenre('${g}')">${g}</span>`
  ).join("");
}

function filterGenre(genre) {
  activeGenre = genre;
  buildGenrePills();
  renderMovieList();
}

function searchMovies() {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(renderMovieList, 200);
}

function renderMovieList() {
  const q = (document.getElementById("movieSearch")?.value || "").toLowerCase().trim();
  let movies = allMovies;

  if (activeGenre !== "All") movies = movies.filter(m => m.genre === activeGenre);
  if (q) movies = movies.filter(m =>
    m.title.toLowerCase().includes(q) || m.genre.toLowerCase().includes(q)
  );

  document.getElementById("movieCount").textContent = movies.length;

  const GENRE_ICONS = {
    Drama: "🎭", Action: "💥", "Sci-Fi": "🚀", Crime: "🔫", Thriller: "😱",
    War: "⚔️", Animation: "🎨", Romance: "❤️", Comedy: "😂", Horror: "👻",
    Biography: "📖", Mystery: "🔍",
  };

  document.getElementById("movieList").innerHTML = movies.map(m => `
    <div class="movie-item ${selectedMovie?.title === m.title ? 'selected' : ''}"
         onclick='selectMovie(${JSON.stringify(m)})'>
      <div class="mi-poster">${GENRE_ICONS[m.genre] || "🎬"}</div>
      <div class="mi-info">
        <div class="mi-title">${m.title}</div>
        <div class="mi-meta">${m.genre}</div>
      </div>
      <div class="mi-rating">⭐ ${m.rating}</div>
    </div>
  `).join("");
}

function selectMovie(movie) {
  selectedMovie = movie;
  document.getElementById("selectedBanner").classList.remove("hidden");
  document.getElementById("selTitle").textContent = movie.title;
  document.getElementById("selMeta").textContent  = `${movie.genre} · ⭐ ${movie.rating}`;
  renderMovieList(); // re-highlight
}

function clearMovie() {
  selectedMovie = null;
  document.getElementById("selectedBanner").classList.add("hidden");
  renderMovieList();
}

/* ══════════════════════════════════════════════════════════════
   REVIEW
══════════════════════════════════════════════════════════════ */
function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll(".ptab").forEach(t =>
    t.classList.toggle("active", t.dataset.tab === tab)
  );
  document.getElementById("textTab").classList.toggle("active",  tab === "text");
  document.getElementById("videoTab").classList.toggle("active", tab === "video");
}

// Character counter
document.addEventListener("DOMContentLoaded", () => {
  const ta = document.getElementById("reviewText");
  if (ta) ta.addEventListener("input", () => {
    document.getElementById("charCount").textContent = ta.value.length;
  });

  // Drag & drop
  const dz = document.getElementById("dropZone");
  if (dz) {
    dz.addEventListener("dragover",  e => { e.preventDefault(); dz.style.borderColor = "var(--accent)"; });
    dz.addEventListener("dragleave", () => { dz.style.borderColor = ""; });
    dz.addEventListener("drop", e => {
      e.preventDefault(); dz.style.borderColor = "";
      const file = e.dataTransfer.files[0];
      if (file) setFile(file);
    });
  }
});

function handleFileSelect(e) { if (e.target.files[0]) setFile(e.target.files[0]); }

function setFile(file) {
  selectedFile = file;
  const el = document.getElementById("fileInfo");
  el.textContent = `✅ ${file.name}  (${(file.size/1024/1024).toFixed(2)} MB)`;
  el.classList.remove("hidden");
}

async function submitReview() {
  hideAlert(); hideResults(); setLoading(true);
  try {
    let data;
    if (currentTab === "text") {
      const text = document.getElementById("reviewText").value.trim();
      if (!text) { showAlert("Please write a review first.", "warning"); return; }
      data = await analyzeText(text);
    } else {
      if (!selectedFile) { showAlert("Please select a video file.", "warning"); return; }
      data = await analyzeVideo(selectedFile);
    }
    if (data.error === "blocked") { showAlert(data.message, "danger"); return; }
    if (data.error)               { showAlert(data.error,   "danger"); return; }

    // Warn if results are unreliable due to low confidence
    if (data.low_confidence) {
      showAlert(
        "⚠️ Low confidence results — the text may be unclear or too short for reliable analysis. " +
        "For video reviews, please record yourself speaking clearly into the microphone.",
        "warning"
      );
    }

    renderResults(data);
  } catch {
    showAlert("Cannot reach the backend. Make sure Flask is running on port 5000.", "danger");
  } finally { setLoading(false); }
}

async function analyzeText(text) {
  const res = await fetch(`${API}/analyze/text`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, user_id: currentUser }),
  });
  return res.json();
}

async function analyzeVideo(file) {
  const form = new FormData();
  form.append("video", file); form.append("user_id", currentUser);
  const res = await fetch(`${API}/analyze/video`, { method: "POST", body: form });
  return res.json();
}

/* ══════════════════════════════════════════════════════════════
   RENDER RESULTS
══════════════════════════════════════════════════════════════ */
function renderResults(data) {
  const sent  = data.sentiment;
  const sarc  = data.sarcasm;
  const harsh = data.harsh;

  // Transcribed
  if (data.transcribed_text) {
    document.getElementById("transcribedText").textContent = data.transcribed_text;
    document.getElementById("transcribedCard").classList.remove("hidden");
  } else {
    document.getElementById("transcribedCard").classList.add("hidden");
  }

  // Sentiment card
  const sl = document.getElementById("sentimentLabel");
  sl.textContent = sent.label; sl.className = `mc-value ${sent.label.toLowerCase()}`;
  document.getElementById("sentimentIcon").textContent = sent.label === "Positive" ? "😊" : "😞";
  setBar("sentimentBar", sent.confidence, sent.label === "Positive" ? "var(--green)" : "var(--red)");
  document.getElementById("sentimentConf").textContent = `Confidence: ${pct(sent.confidence)}`;
  document.getElementById("cardSentiment").className =
    `metric-card ${sent.label === "Positive" ? "positive-card" : "negative-card"}`;

  // Header badge — best model + both accuracies + live confidence for this review
  document.getElementById("modelName").textContent =
    `${sent.model_used} ✓`;
  document.getElementById("modelAccuracy").textContent =
    `CNN ${pct(sent.cnn_metrics.accuracy)} · RNN ${pct(sent.rnn_metrics.accuracy)}`;

  // Show a note if sarcasm flipped the sentiment
  if (sent.sarcasm_flipped) {
    showAlert("⚠️ Sarcasm detected — sentiment has been adjusted to reflect the true meaning.", "warning");
  }

  // Sarcasm card
  const saLabel = document.getElementById("sarcasmLabel");
  saLabel.textContent = sarc.is_sarcastic ? "Sarcastic" : "Not Sarcastic";
  saLabel.className   = `mc-value ${sarc.is_sarcastic ? "sarcastic" : "not-sarcastic"}`;
  setBar("sarcasmBar", sarc.confidence, sarc.is_sarcastic ? "var(--yellow)" : "var(--green)");
  document.getElementById("sarcasmConf").textContent = `Confidence: ${pct(sarc.confidence)}`;
  document.getElementById("cardSarcasm").className =
    `metric-card ${sarc.is_sarcastic ? "warn-card" : "positive-card"}`;

  // Harsh card
  const hLabel = document.getElementById("harshLabel");
  hLabel.textContent = harsh.is_harsh ? "Harsh" : "Clean";
  hLabel.className   = `mc-value ${harsh.is_harsh ? "harsh" : "clean"}`;
  setBar("harshBar", harsh.confidence, harsh.is_harsh ? "var(--red)" : "var(--green)");
  document.getElementById("harshConf").textContent = `Confidence: ${pct(harsh.confidence)}`;
  document.getElementById("cardHarsh").className =
    `metric-card ${harsh.is_harsh ? "negative-card" : "positive-card"}`;

  // User status
  const us = data.user_status;
  if (us?.blocked)      showAlert(us.message, "danger");
  else if (us?.warning) showAlert(us.message, "warning");

  // Model metrics
  renderMetrics(sent.cnn_metrics, sent.rnn_metrics, sent.model_used);

  // Recommendations
  renderRecs(data.recommendations, sent.label);

  // Pie chart
  sent.label === "Positive" ? sessionPos++ : sessionNeg++;
  document.getElementById("ssPos").textContent = sessionPos;
  document.getElementById("ssNeg").textContent = sessionNeg;
  renderPieChart();

  document.getElementById("resultsSection").classList.remove("hidden");
}

function setBar(id, val, color) {
  const b = document.getElementById(id);
  b.style.width = `${(val * 100).toFixed(1)}%`;
  b.style.background = color;
}

function pct(v) { return `${(v * 100).toFixed(1)}%`; }

function renderMetrics(cnn, rnn, best) {
  const keys   = ["accuracy", "precision", "recall", "f1"];
  const labels = { accuracy: "Accuracy", precision: "Precision", recall: "Recall", f1: "F1-Score" };

  ["cnn", "rnn"].forEach(m => {
    const metrics = m === "cnn" ? cnn : rnn;
    document.getElementById(`${m}Metrics`).innerHTML =
      keys.map(k => `<div class="mrow"><span>${labels[k]}</span><span>${pct(metrics[k])}</span></div>`).join("");
  });

  if (metricsChart) metricsChart.destroy();
  metricsChart = new Chart(document.getElementById("metricsChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: ["Accuracy", "Precision", "Recall", "F1"],
      datasets: [
        { label: "CNN",          data: keys.map(k => +(cnn[k]*100).toFixed(1)), backgroundColor: "rgba(108,99,255,.75)", borderRadius: 5 },
        { label: "RNN (BiLSTM)", data: keys.map(k => +(rnn[k]*100).toFixed(1)), backgroundColor: "rgba(255,101,132,.75)", borderRadius: 5 },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: "#e2e8f0", font: { size: 11 } } },
        title:  { display: true, text: `Best: ${best}`, color: "#a78bfa", font: { size: 12 } },
      },
      scales: {
        x: { ticks: { color: "#7c85a8", font: { size: 10 } }, grid: { color: "#272b45" } },
        y: { ticks: { color: "#7c85a8", callback: v => v + "%", font: { size: 10 } }, grid: { color: "#272b45" }, min: 0, max: 100 },
      },
    },
  });
}

function renderRecs(recs, sentiment) {
  document.getElementById("recsTitle").textContent =
    sentiment === "Positive" ? "🎬 You might also enjoy…" : "🎬 Try these highly-rated films instead";
  document.getElementById("recsList").innerHTML = recs.map(r => `
    <div class="rec-card">
      <div class="rec-title">${r.title}</div>
      <div class="rec-genre">${r.genre}</div>
      <div class="rec-rating">⭐ ${r.rating}</div>
    </div>
  `).join("");
}

function renderPieChart() {
  if (sentimentChart) sentimentChart.destroy();
  sentimentChart = new Chart(document.getElementById("sentimentChart").getContext("2d"), {
    type: "doughnut",
    data: {
      labels: ["Positive", "Negative"],
      datasets: [{
        data: [sessionPos, sessionNeg],
        backgroundColor: ["rgba(74,222,128,.8)", "rgba(248,113,113,.8)"],
        borderColor:     ["#4ade80", "#f87171"],
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      cutout: "65%",
      plugins: {
        legend: { labels: { color: "#e2e8f0", font: { size: 11 } } },
      },
    },
  });
}

/* ── UI Helpers ───────────────────────────────────────────────── */
function setLoading(on) {
  const btn = document.getElementById("submitBtn");
  btn.disabled = on;
  document.getElementById("btnText").textContent = on ? "Analyzing…" : "🔍 Analyze Review";
  document.getElementById("btnSpinner").classList.toggle("hidden", !on);
}
function showAlert(msg, type) {
  const el = document.getElementById("alertBanner");
  el.textContent = msg; el.className = `alert-bar ${type}`;
  el.classList.remove("hidden");
}
function hideAlert()   { document.getElementById("alertBanner").classList.add("hidden"); }
function hideResults() { document.getElementById("resultsSection").classList.add("hidden"); }
