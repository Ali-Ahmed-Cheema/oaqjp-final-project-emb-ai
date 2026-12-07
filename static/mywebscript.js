"use strict";

const emotionForm = document.getElementById("emotion-form");
const responseElement = document.getElementById("system_response");

emotionForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    responseElement.hidden = false;
    responseElement.classList.remove("error");
    responseElement.textContent = "Analyzing...";

    try {
        const response = await fetch(emotionForm.action, {
            method: "POST",
            body: new FormData(emotionForm),
        });
        responseElement.textContent = await response.text();
        responseElement.classList.toggle("error", !response.ok);
    } catch (error) {
        responseElement.textContent = `Request failed: ${error.message}`;
        responseElement.classList.add("error");
    }
});
