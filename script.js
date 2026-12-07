
document.addEventListener("DOMContentLoaded", () => {

    const sections = document.querySelectorAll(".page-section");
    const navItems = document.querySelectorAll(".nav-item");
    const breadcrumb = document.getElementById("breadcrumb");

    let selectedFile = null;
    let datasetColumns = [];
    let trainedFeatures = [];


    // WORKFLOW NAVIGATION

    function showStep(step) {

        sections.forEach(section => {
            section.classList.toggle("active", section.id === step);
        });

        navItems.forEach(item => {
            item.classList.toggle("active", item.dataset.step === step);
        });

        const activeItem = document.querySelector(
            `.nav-item[data-step="${step}"]`
        );

        if (activeItem && breadcrumb) {
            breadcrumb.textContent = activeItem.innerText.trim();
        }

        window.scrollTo({
            top: 0,
            behavior: "smooth"
        });
    }

    navItems.forEach(item => {
        item.addEventListener("click", () => {
            showStep(item.dataset.step);
        });
    });

    document.querySelectorAll("[data-next]").forEach(button => {
        button.addEventListener("click", () => {
            showStep(button.dataset.next);
        });
    });


    // FILE SELECTION

    const fileInput = document.getElementById("dataset");
    const dropArea = document.getElementById("dropArea");

    fileInput.addEventListener("change", () => {
        if (fileInput.files.length) {
            selectFile(fileInput.files[0]);
        }
    });

    function selectFile(file) {

        if (!file.name.toLowerCase().endsWith(".csv")) {
            showMessage("message", "Please select a CSV file.", true);
            return;
        }

        selectedFile = file;

        dropArea.querySelector("h3").textContent = file.name;
        dropArea.querySelector("p").textContent =
            `${(file.size / 1024 / 1024).toFixed(2)} MB selected`;

        showMessage("message", "File selected successfully.");
    }

    dropArea.addEventListener("dragover", event => {
        event.preventDefault();
        dropArea.classList.add("dragover");
    });

    dropArea.addEventListener("dragleave", () => {
        dropArea.classList.remove("dragover");
    });

    dropArea.addEventListener("drop", event => {
        event.preventDefault();
        dropArea.classList.remove("dragover");

        const file = event.dataTransfer.files[0];

        if (file) {
            selectFile(file);
        }
    });


    // HELPER: SHOW MESSAGES

    function showMessage(elementId, message, error = false) {

        const element = document.getElementById(elementId);

        element.textContent = message;
        element.style.color = error ? "#dc3545" : "#17a879";
    }


    // STEP 1: UPLOAD DATASET

    document.getElementById("uploadBtn").addEventListener("click", async () => {

        if (!selectedFile) {
            showMessage("message", "Please select a CSV file first.", true);
            return;
        }

        const formData = new FormData();
        formData.append("file", selectedFile);

        const button = document.getElementById("uploadBtn");
        button.disabled = true;
        button.textContent = "Uploading...";

        try {

            const response = await fetch("/upload", {
                method: "POST",
                body: formData
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.message || "Upload failed.");
            }

            datasetColumns = result.columns;

            document.getElementById("rowCount").textContent = result.rows;
            document.getElementById("columnCount").textContent = result.column_count;
            document.getElementById("numericCount").textContent = result.numeric_count;
            document.getElementById("categoricalCount").textContent = result.categorical_count;

            displayTable(result.columns, result.preview);

            const targetSelect = document.getElementById("targetColumn");

            targetSelect.innerHTML = '<option value="">Select target column</option>';

            result.columns.forEach(column => {
                const option = document.createElement("option");
                option.value = column;
                option.textContent = column;
                targetSelect.appendChild(option);
            });

            showMessage("message", result.message);
            showStep("explore");

        } catch (error) {

            showMessage("message", error.message, true);

        } finally {

            button.disabled = false;
            button.innerHTML = 'Upload Dataset <span>→</span>';

        }

    });


    // DATASET TABLE

    function displayTable(columns, rows) {

        const table = document.getElementById("previewTable");

        table.innerHTML = "";

        const thead = document.createElement("thead");
        const headerRow = document.createElement("tr");

        columns.forEach(column => {
            const th = document.createElement("th");
            th.textContent = column;
            headerRow.appendChild(th);
        });

        thead.appendChild(headerRow);

        const tbody = document.createElement("tbody");

        rows.forEach(row => {

            const tr = document.createElement("tr");

            columns.forEach(column => {

                const td = document.createElement("td");
                td.textContent = row[column] ?? "—";

                tr.appendChild(td);

            });

            tbody.appendChild(tr);

        });

        table.appendChild(thead);
        table.appendChild(tbody);
    }


    // STEP 3: PREPROCESSING

    document.getElementById("preprocessBtn").addEventListener("click", async () => {

        const settings = {
            missing: document.getElementById("missingValues").value,
            duplicates: document.getElementById("duplicates").value,
            scaling: document.getElementById("scaling").value
        };

        try {

            const response = await fetch("/preprocess", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(settings)
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.message);
            }

            showMessage("preprocessMessage", result.message);

        } catch (error) {

            showMessage("preprocessMessage", error.message, true);

        }

    });


    // STEP 4: MODEL SELECTION

    const modelCards = document.querySelectorAll(".model-card");

    modelCards.forEach(card => {

        card.addEventListener("click", () => {

            modelCards.forEach(item => item.classList.remove("selected"));

            card.classList.add("selected");

            const radio = card.querySelector("input");
            radio.checked = true;

            document.getElementById("selectedModelName").textContent =
                card.querySelector("h3").textContent;

        });

    });


    // STEP 5: TRAIN MODEL

    document.getElementById("trainBtn").addEventListener("click", async () => {

        const target = document.getElementById("targetColumn").value;

        const selectedModel = document.querySelector(
            'input[name="model"]:checked'
        );

        if (!target) {
            showMessage("trainingMessage", "Please select a target column.", true);
            return;
        }

        if (!selectedModel) {
            showMessage("trainingMessage", "Please select a model.", true);
            return;
        }

        const payload = {
            target: target,
            model: selectedModel.value,
            train_size: document.getElementById("trainSize").value
        };

        const button = document.getElementById("trainBtn");

        button.disabled = true;
        button.textContent = "Training Model...";

        document.getElementById("trainingStatus").textContent = "Training...";

        try {

            const response = await fetch("/train", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(payload)
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.message);
            }

            trainedFeatures = result.features || [];

            document.getElementById("accuracy").textContent =
                result.accuracy + "%";

            document.getElementById("precision").textContent =
                result.precision + "%";

            document.getElementById("recall").textContent =
                result.recall + "%";

            document.getElementById("f1score").textContent =
                result.f1_score + "%";

            document.getElementById("trainingStatus").textContent =
                "Completed";

            document.getElementById("evaluationMessage").textContent =
                result.message;

            createPredictionFields();

            showMessage("trainingMessage", result.message);

            showStep("evaluate");

        } catch (error) {

            document.getElementById("trainingStatus").textContent =
                "Failed";

            showMessage("trainingMessage", error.message, true);

        } finally {

            button.disabled = false;
            button.textContent = "Start Model Training →";

        }

    });


    // CREATE PREDICTION INPUT FIELDS

    function createPredictionFields() {

        const container = document.getElementById("predictionInputs");

        container.innerHTML = "";

        trainedFeatures.forEach(feature => {

            const field = document.createElement("div");
            field.className = "prediction-field";

            const label = document.createElement("label");
            label.textContent = feature;
            label.htmlFor = `feature_${feature}`;

            const input = document.createElement("input");
            input.type = "text";
            input.id = `feature_${feature}`;
            input.name = feature;
            input.placeholder = `Enter ${feature}`;

            field.appendChild(label);
            field.appendChild(input);

            container.appendChild(field);

        });

    }


    // STEP 7: PREDICTION

    document.getElementById("predictBtn").addEventListener("click", async () => {

        if (!trainedFeatures.length) {
            showMessage("predictionResult", "Train a model first.", true);
            return;
        }

        const inputs = {};

        trainedFeatures.forEach(feature => {

            const input = document.getElementById(`feature_${feature}`);

            inputs[feature] = input.value;

        });

        const button = document.getElementById("predictBtn");

        button.disabled = true;
        button.textContent = "Generating...";

        try {

            const response = await fetch("/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ inputs: inputs })
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.message);
            }

            const resultBox = document.getElementById("predictionResult");

            resultBox.querySelector("span").textContent =
                "Prediction Result";

            resultBox.querySelector("h2").textContent =
                result.prediction;

        } catch (error) {

            const resultBox = document.getElementById("predictionResult");

            resultBox.querySelector("span").textContent = "Error";

            resultBox.querySelector("h2").textContent = error.message;

        } finally {

            button.disabled = false;
            button.textContent = "Generate Prediction →";

        }

    });

});
