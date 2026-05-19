document.getElementById("analyzeBtn").addEventListener("click", () => {
    const review = document.getElementById("review").value;
    const result = document.getElementById("result");

    if (!review.trim()) {
        result.textContent = "⚠️ Please enter a review";
        result.className = "";
        return;
    }

    result.textContent = "Analyzing...";
    result.className = "";

    fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ review: review })
    })
    .then(response => response.json())
    .then(data => {
        const sentiment = data.sentiment.toLowerCase();

        result.textContent = `Sentiment: ${sentiment.toUpperCase()}`;

        // Remove old classes
        result.classList.remove("positive", "negative", "neutral");

        // Add color based on sentiment
        if (sentiment === "positive") {
            result.classList.add("positive");
        } else if (sentiment === "negative") {
            result.classList.add("negative");
        } else {
            result.classList.add("neutral");
        }
    })
    .catch(error => {
        console.error(error);
        result.textContent = "❌ Error analyzing sentiment";
        result.className = "neutral";
    });
});

document.getElementById("clearBtn").addEventListener("click", () => {
    document.getElementById("review").value = "";
    const result = document.getElementById("result");
    result.textContent = "";
    result.classList.remove("positive", "negative", "neutral");
});