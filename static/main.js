const form = document.getElementById("reviewForm");
const reviewBox = document.getElementById("reviewBox");
const analyzeButton = document.getElementById("analyzeButton");
const characterCount = document.getElementById("characterCount");
const resultCard = document.getElementById("resultCard");
const serviceStatus = document.getElementById("serviceStatus");
const statusText = document.getElementById("statusText");
const featuredReviewCountdown = document.getElementById("featuredReviewCountdown");
const featuredSuggestions = [
  {
    sentiment: "positive",
    button: document.getElementById("positiveReviewButton"),
    text: document.getElementById("positiveReviewText"),
  },
  {
    sentiment: "negative",
    button: document.getElementById("negativeReviewButton"),
    text: document.getElementById("negativeReviewText"),
  },
];

let featuredReviewIds = [];
let featuredSecondsRemaining = 10;
let isLoadingFeaturedReview = false;

function updateCharacterCount() {
  characterCount.textContent = `${reviewBox.value.length} / 5000`;
}

function showResult({ sentiment, confidence, model_version }) {
  const isPositive = sentiment === "positive";
  resultCard.className = `result-card ${isPositive ? "is-positive" : "is-negative"}`;
  document.getElementById("resultIcon").textContent = isPositive ? "☺" : "☹";
  document.getElementById("resultOverline").textContent = "THE VERDICT";
  document.getElementById("resultTitle").textContent = `${sentiment} vibes`;
  document.getElementById("resultCopy").textContent = isPositive
    ? "Looks like this one left a good feeling."
    : "This review is leaning toward a less-than-happy ending.";
  document.getElementById("confidenceValue").textContent = `${(confidence * 100).toFixed(1)}%`;
  document.getElementById("confidenceBar").style.width = `${Math.max(0, Math.min(100, confidence * 100))}%`;
  document.getElementById("modelVersion").textContent = `MODEL VERSION  ${model_version}`;
  resultCard.hidden = false;
}

function showError(message) {
  resultCard.className = "result-card is-error";
  document.getElementById("resultIcon").textContent = "!";
  document.getElementById("resultOverline").textContent = "SOMETHING WENT WRONG";
  document.getElementById("resultTitle").textContent = "Couldn't read that review";
  document.getElementById("resultCopy").textContent = message;
  document.getElementById("confidenceValue").textContent = "";
  document.getElementById("confidenceBar").style.width = "0";
  document.getElementById("modelVersion").textContent = "";
  resultCard.hidden = false;
}

async function checkModelStatus() {
  try {
    const response = await fetch("/ready");
    if (!response.ok) throw new Error("Model is not ready");
    serviceStatus.classList.add("is-ready");
    statusText.textContent = "Model online";
  } catch {
    serviceStatus.classList.add("is-offline");
    statusText.textContent = "Model unavailable";
  }
}

function updateFeaturedCountdown() {
  featuredReviewCountdown.textContent = `New suggestions in 00:${String(featuredSecondsRemaining).padStart(2, "0")}`;
}

async function loadFeaturedReviews() {
  if (isLoadingFeaturedReview) return;
  isLoadingFeaturedReview = true;

  const query = new URLSearchParams();
  featuredReviewIds.forEach((id) => query.append("exclude_ids", id));
  featuredReviewCountdown.textContent = featuredReviewIds.length === 0
    ? "Loading dataset reviews..."
    : "Finding new suggestions...";

  try {
    const response = await fetch(`/featured-reviews?${query}`);
    const data = await response.json();
    if (!response.ok) {
      const message = typeof data.detail === "string"
        ? data.detail
        : "Sample reviews are temporarily unavailable.";
      throw new Error(message);
    }

    if (!Array.isArray(data.reviews) || data.reviews.length !== featuredSuggestions.length) {
      throw new Error("The dataset did not return both review suggestions.");
    }

    const samples = featuredSuggestions.map((suggestion) => {
      const sample = data.reviews.find((review) => review.sentiment === suggestion.sentiment);
      if (!sample) {
        throw new Error(`The dataset did not return a ${suggestion.sentiment} review.`);
      }
      return { suggestion, sample };
    });

    samples.forEach(({ suggestion, sample }) => {
      const inputReview = sample.review.replace(/<br\s*\/?>/gi, "\n\n");
      suggestion.button.dataset.review = inputReview;
      const displayReview = inputReview.replace(/\s+/g, " ").trim();
      const excerpt = displayReview.length > 200
        ? `${displayReview.slice(0, 200).trimEnd()}…`
        : displayReview;
      suggestion.text.textContent = `“${excerpt}”`;
      suggestion.button.disabled = false;
    });
    featuredReviewIds = data.reviews.map((review) => review.id);
    featuredSecondsRemaining = 10;
    updateFeaturedCountdown();
  } catch (error) {
    console.error("Unable to load random demo reviews.", error);
    featuredReviewCountdown.textContent = featuredReviewIds.length === 0
      ? "Sample reviews are temporarily unavailable. Retrying soon."
      : "Could not refresh. The current suggestions are still available.";
    featuredSecondsRemaining = 10;
    if (featuredReviewIds.length === 0) {
      featuredSuggestions.forEach(({ button }) => {
        button.disabled = true;
      });
    }
  } finally {
    isLoadingFeaturedReview = false;
  }
}

featuredSuggestions.forEach(({ button }) => {
  button.addEventListener("click", () => {
    reviewBox.value = button.dataset.review;
    updateCharacterCount();
    resultCard.hidden = true;
    reviewBox.focus();
  });
});

window.setInterval(() => {
  if (isLoadingFeaturedReview) return;
  featuredSecondsRemaining -= 1;
  if (featuredSecondsRemaining <= 0) {
    featuredSecondsRemaining = 10;
    loadFeaturedReviews();
    return;
  }
  updateFeaturedCountdown();
}, 1000);

reviewBox.addEventListener("input", updateCharacterCount);

document.getElementById("clearButton").addEventListener("click", () => {
  reviewBox.value = "";
  updateCharacterCount();
  resultCard.hidden = true;
  reviewBox.focus();
});

reviewBox.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const review = reviewBox.value.trim();

  if (!review) {
    reviewBox.focus();
    showError("Add a few words about the movie and try again.");
    return;
  }

  analyzeButton.disabled = true;
  analyzeButton.querySelector(".button-label").textContent = "Reading the room...";
  resultCard.className = "result-card is-loading";
  document.getElementById("resultIcon").textContent = "✳";
  document.getElementById("resultOverline").textContent = "GIVE US A MOMENT";
  document.getElementById("resultTitle").textContent = "Reading between the lines";
  document.getElementById("resultCopy").textContent = "Our model is finding the feeling behind the words.";
  document.getElementById("confidenceValue").textContent = "";
  document.getElementById("confidenceBar").style.width = "0";
  document.getElementById("modelVersion").textContent = "";
  resultCard.hidden = false;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review }),
    });
    const data = await response.json();

    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "Please check the review and try again.";
      throw new Error(detail);
    }

    showResult(data);
  } catch (error) {
    showError(error instanceof Error ? error.message : "The request failed. Please try again.");
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.querySelector(".button-label").textContent = "Analyze the vibe";
  }
});

checkModelStatus();
loadFeaturedReviews();
