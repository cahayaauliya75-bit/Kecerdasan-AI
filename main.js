import { pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js";

const SAMPLE_QUERY = `Teknologi kecerdasan buatan berkembang sangat cepat. Banyak perusahaan mulai menggunakan AI untuk meningkatkan efisiensi kerja. Dalam beberapa tahun terakhir, otomatisasi menjadi bagian penting dari transformasi digital.`;

const SAMPLE_REFERENCES = `Kecerdasan buatan berkembang pesat dan mulai dipakai oleh banyak perusahaan untuk meningkatkan efisiensi.
Otomatisasi kini menjadi elemen penting dalam transformasi digital di berbagai industri.
AI membantu perusahaan bekerja lebih cepat, lebih hemat, dan lebih akurat.`;

const queryTextEl = document.getElementById("queryText");
const referenceInputEl = document.getElementById("referenceInput");
const thresholdEl = document.getElementById("threshold");
const thresholdValueEl = document.getElementById("thresholdValue");
const analyzeBtn = document.getElementById("analyzeBtn");
const sampleBtn = document.getElementById("sampleBtn");
const clearBtn = document.getElementById("clearBtn");
const resultsEl = document.getElementById("results");
const statusTextEl = document.getElementById("statusText");
const loadingEl = document.getElementById("loading");
const totalSentencesEl = document.getElementById("totalSentences");
const matchCountEl = document.getElementById("matchCount");
const avgScoreEl = document.getElementById("avgScore");
const levelTextEl = document.getElementById("levelText");
const txtFileEl = document.getElementById("txtFile");

let extractorPromise = null;

thresholdEl.addEventListener("input", () => {
  thresholdValueEl.textContent = Number(thresholdEl.value).toFixed(2);
});

sampleBtn.addEventListener("click", () => {
  queryTextEl.value = SAMPLE_QUERY;
  referenceInputEl.value = SAMPLE_REFERENCES;
  statusTextEl.textContent = "Contoh data sudah dimuat.";
});

clearBtn.addEventListener("click", () => {
  queryTextEl.value = "";
  referenceInputEl.value = "";
  resultsEl.className = "results-empty";
  resultsEl.textContent = "Hasil analisis akan muncul di sini.";
  statusTextEl.textContent = "Siap untuk dianalisis.";
  totalSentencesEl.textContent = "0";
  matchCountEl.textContent = "0";
  avgScoreEl.textContent = "0.00";
  levelTextEl.textContent = "-";
});

txtFileEl.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const text = await file.text();
  queryTextEl.value = text;
  statusTextEl.textContent = "File berhasil dimuat.";
});

function splitSentences(text) {
  return text
    .replace(/\n+/g, " ")
    .split(/[.!?]+\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function cosineSimilarity(a, b) {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const len = Math.min(a.length, b.length);

  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

function getLevel(avgScore) {
  if (avgScore > 0.85) return { label: "TINGGI", tone: "danger" };
  if (avgScore > 0.7) return { label: "SEDANG", tone: "warning" };
  if (avgScore > 0.5) return { label: "RENDAH", tone: "info" };
  return { label: "AMAN", tone: "safe" };
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderResults(results) {
  if (!results.length) {
    resultsEl.className = "results-empty";
    resultsEl.textContent = "Tidak ada kalimat yang bisa dianalisis.";
    return;
  }

  resultsEl.className = "result-list";
  resultsEl.innerHTML = results
    .map((item, index) => {
      const pct = Math.round(item.score * 100);
      const statusClass = item.status ? "status-danger" : "status-safe";
      const itemClass = item.status ? "danger" : "safe";

      return `
        <details class="result-item ${itemClass}">
          <summary class="result-summary">
            <div>
              <div class="result-title">Kalimat ${index + 1}</div>
              <div class="result-score">Skor kemiripan ${pct}%</div>
            </div>
            <span class="status-badge ${statusClass}">
              ${item.status ? "PLAGIAT" : "AMAN"}
            </span>
          </summary>
          <div class="result-detail">
            <div class="block">
              <div class="block-label">Teks Anda</div>
              <div class="block-text">${escapeHtml(item.sentence)}</div>
            </div>
            <div class="block">
              <div class="block-label">Referensi Mirip</div>
              <div class="block-text">${escapeHtml(item.match)}</div>
            </div>
          </div>
        </details>
      `;
    })
    .join("");
}

async function getExtractor() {
  if (!extractorPromise) {
    extractorPromise = pipeline(
      "feature-extraction",
      "Xenova/all-MiniLM-L6-v2"
    );
  }
  return extractorPromise;
}

async function getEmbedding(text) {
  const extractor = await getExtractor();
  const output = await extractor(text, {
    pooling: "mean",
    normalize: true,
  });

  if (typeof output.tolist === "function") return output.tolist().flat(Infinity);
  if (output?.data) return Array.from(output.data);
  if (Array.isArray(output)) return output.flat(Infinity);
  return Array.from(output);
}

async function plagiarismChecker(queryText, referenceTexts, threshold) {
  const querySentences = splitSentences(queryText);
  const referenceEmbeddings = [];

  for (const ref of referenceTexts) {
    referenceEmbeddings.push(await getEmbedding(ref));
  }

  const results = [];
  let totalScore = 0;
  let matchCount = 0;

  for (const sentence of querySentences) {
    const qEmbedding = await getEmbedding(sentence);

    let bestIdx = 0;
    let bestScore = -1;

    referenceEmbeddings.forEach((refEmbedding, idx) => {
      const score = cosineSimilarity(qEmbedding, refEmbedding);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    });

    const isPlagiarized = bestScore >= threshold;

    if (isPlagiarized) {
      totalScore += bestScore;
      matchCount += 1;
    }

    results.push({
      sentence,
      match: referenceTexts[bestIdx],
      score: bestScore,
      status: isPlagiarized,
    });
  }

  const avgScore = matchCount ? totalScore / matchCount : 0;
  const level = getLevel(avgScore);

  return { results, avgScore, matchCount, level };
}

analyzeBtn.addEventListener("click", async () => {
  const queryText = queryTextEl.value.trim();
  const referenceTexts = referenceInputEl.value
    .split("\n")
    .map((t) => t.trim())
    .filter(Boolean);
  const threshold = Number(thresholdEl.value);

  if (!queryText || !referenceTexts.length) {
    statusTextEl.textContent = "Isi teks dan referensi terlebih dahulu.";
    return;
  }

  try {
    loadingEl.classList.remove("hidden");
    analyzeBtn.disabled = true;
    statusTextEl.textContent = "Sedang memproses model AI...";

    const { results, avgScore, matchCount, level } = await plagiarismChecker(
      queryText,
      referenceTexts,
      threshold
    );

    totalSentencesEl.textContent = String(results.length);
    matchCountEl.textContent = String(matchCount);
    avgScoreEl.textContent = avgScore.toFixed(2);
    levelTextEl.textContent = level.label;

    renderResults(results);
    statusTextEl.textContent = `Analisis selesai. Level deteksi: ${level.label}.`;
  } catch (error) {
    console.error(error);
    statusTextEl.textContent = "Terjadi error saat analisis.";
    resultsEl.className = "results-empty";
    resultsEl.textContent =
      "Gagal memproses model. Cek koneksi internet dan buka halaman lewat server lokal, bukan file langsung.";
  } finally {
    loadingEl.classList.add("hidden");
    analyzeBtn.disabled = false;
  }
});