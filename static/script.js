const fileInput = document.getElementById("file");
const drop = document.getElementById("drop");
const preview = document.getElementById("preview");
const hint = document.getElementById("hint");
const goBtn = document.getElementById("go");
const errorEl = document.getElementById("error");
const resultEl = document.getElementById("result");

let selected = null;

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.hidden = !msg;
}

function setFile(file) {
  if (!file) return;
  selected = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  hint.hidden = true;
  goBtn.disabled = false;
  resultEl.hidden = true;
  showError("");
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));

["dragenter", "dragover"].forEach((ev) =>
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.add("over");
  })
);
["dragleave", "drop"].forEach((ev) =>
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.remove("over");
  })
);
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

goBtn.addEventListener("click", async () => {
  if (!selected) return;
  goBtn.disabled = true;
  goBtn.textContent = "Analysing...";
  showError("");

  const form = new FormData();
  form.append("image", selected);

  try {
    const res = await fetch("/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");
    render(data);
  } catch (err) {
    showError(err.message);
  } finally {
    goBtn.disabled = false;
    goBtn.textContent = "Predict disease";
  }
});

function render(d) {
  document.getElementById("crop").textContent = d.crop;
  const disease = document.getElementById("disease");
  disease.textContent = d.disease;
  disease.className = d.healthy ? "good" : "bad";
  document.getElementById("conf").textContent = d.confidence + "%";
  document.getElementById("barfill").style.width = d.confidence + "%";
  document.getElementById("warn").hidden = !d.low_confidence;
  document.getElementById("advice").textContent = d.advice;

  const list = document.getElementById("top3");
  list.innerHTML = "";
  d.top3.forEach((t) => {
    const li = document.createElement("li");
    li.textContent = t.label + " (" + t.confidence + "%)";
    list.appendChild(li);
  });
  resultEl.hidden = false;
  resultEl.scrollIntoView({ behavior: "smooth" });
}
