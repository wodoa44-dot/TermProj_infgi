/*
 * Program: Manual Floor Plan Crop
 * Author: Jinju Kim
 * Date: 2026. 12. 09
 * Version: 1.0
 *
 * Description:
 * Allow users to select a floor plan region before AI inference.
 * Preserve the original image resolution within the selected area.
 *
 * Input:
 * Uploaded image file.
 *
 * Output:
 * Cropped PNG file, original file, or null if cancelled.
 */

"use strict";

async function openManualCrop(file) {

    // Step 1. Validate the uploaded image.

    if (!file || !file.type.startsWith("image/")) {
        throw new Error("Please select a valid image file.");
    }

    const imageURL = URL.createObjectURL(file);
    const image = new Image();

    try {

        await new Promise((resolve, reject) => {
            image.onload = resolve;
            image.onerror = () => {
                reject(new Error("Could not load the image."));
            };
            image.src = imageURL;
        });

        return await new Promise((resolve, reject) => {

            // Step 2. Create the crop dialog.

            const dialog = document.createElement("dialog");

            Object.assign(dialog.style, {
                width: "min(920px, 92vw)",
                maxHeight: "94vh",
                padding: "24px",
                border: "1px solid #d6dee6",
                borderRadius: "12px",
                background: "#ffffff",
                color: "#243447",
                overflow: "auto",
                boxSizing: "border-box"
            });

            const title = document.createElement("h2");
            title.textContent = "Select your floor plan";

            Object.assign(title.style, {
                margin: "0 0 8px",
                fontSize: "22px"
            });

            const description = document.createElement("p");

            description.textContent =
                "Drag around the entire floor plan. " +
                "Exclude unnecessary margins, text and tables.";

            Object.assign(description.style, {
                margin: "0 0 16px",
                fontSize: "14px",
                color: "#64748b"
            });

            // Step 3. Calculate the preview dimensions.

            const maxWidth = Math.min(
                840,
                window.innerWidth * 0.82
            );

            const maxHeight = Math.min(
                650,
                window.innerHeight * 0.58
            );

            const previewScale = Math.min(
                maxWidth / image.naturalWidth,
                maxHeight / image.naturalHeight,
                1
            );

            const canvas = document.createElement("canvas");

            canvas.width = Math.max(
                1,
                Math.round(image.naturalWidth * previewScale)
            );

            canvas.height = Math.max(
                1,
                Math.round(image.naturalHeight * previewScale)
            );

            Object.assign(canvas.style, {
                display: "block",
                maxWidth: "100%",
                height: "auto",
                margin: "0 auto",
                cursor: "crosshair",
                touchAction: "none",
                userSelect: "none",
                background: "#ffffff"
            });

            const context = canvas.getContext("2d");

            const canvasContainer = document.createElement("div");

            Object.assign(canvasContainer.style, {
                background: "#eef2f6",
                border: "1px solid #d6dee6",
                borderRadius: "8px",
                padding: "8px",
                overflow: "hidden"
            });

            canvasContainer.appendChild(canvas);

            // Step 4. Initialize crop selection.

            let startPoint = null;
            let selection = null;
            let dragging = false;
            let activePointer = null;
            let finished = false;

            const status = document.createElement("p");

            Object.assign(status.style, {
                margin: "12px 0",
                fontSize: "13px",
                color: "#64748b"
            });

            function getPointerPosition(event) {

                const bounds = canvas.getBoundingClientRect();

                const x =
                    (event.clientX - bounds.left) *
                    canvas.width / bounds.width;

                const y =
                    (event.clientY - bounds.top) *
                    canvas.height / bounds.height;

                return {
                    x: Math.max(
                        0,
                        Math.min(canvas.width, x)
                    ),
                    y: Math.max(
                        0,
                        Math.min(canvas.height, y)
                    )
                };
            }

            function getOriginalCropBox() {

                if (!selection) return null;

                const scaleX =
                    image.naturalWidth / canvas.width;

                const scaleY =
                    image.naturalHeight / canvas.height;

                const left = Math.max(
                    0,
                    Math.floor(selection.x * scaleX)
                );

                const top = Math.max(
                    0,
                    Math.floor(selection.y * scaleY)
                );

                const right = Math.min(
                    image.naturalWidth,
                    Math.ceil(
                        (selection.x + selection.width) * scaleX
                    )
                );

                const bottom = Math.min(
                    image.naturalHeight,
                    Math.ceil(
                        (selection.y + selection.height) * scaleY
                    )
                );

                return {
                    x: left,
                    y: top,
                    width: right - left,
                    height: bottom - top
                };
            }

            function hasValidSelection() {

                const box = getOriginalCropBox();

                return (
                    box !== null &&
                    box.width >= 32 &&
                    box.height >= 32
                );
            }

            // Step 5. Create dialog buttons.

            function createButton(text, primary = false) {

                const button = document.createElement("button");

                button.type = "button";
                button.textContent = text;

                Object.assign(button.style, {
                    padding: "10px 16px",
                    border: "1px solid #cbd5e1",
                    borderRadius: "7px",
                    background: primary ? "#315d8c" : "#ffffff",
                    color: primary ? "#ffffff" : "#334155",
                    fontSize: "14px",
                    fontWeight: "600",
                    cursor: "pointer"
                });

                return button;
            }

            const resetButton = createButton("Reset");

            const cancelButton = createButton("Cancel");

            const skipButton = createButton("Use original");

            const applyButton = createButton("Apply Crop", true);

            const controls = document.createElement("div");

            Object.assign(controls.style, {
                display: "flex",
                justifyContent: "flex-end",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "8px"
            });

            controls.append(
                resetButton,
                cancelButton,
                skipButton,
                applyButton
            );

            // Step 6. Draw the image and crop overlay.

            function drawPreview() {

                context.clearRect(
                    0,
                    0,
                    canvas.width,
                    canvas.height
                );

                context.drawImage(
                    image,
                    0,
                    0,
                    canvas.width,
                    canvas.height
                );

                if (!selection) {

                    status.textContent =
                        "Original image: " +
                        image.naturalWidth + " x " +
                        image.naturalHeight + " px. " +
                        "Drag to select an area.";

                } else {

                    const { x, y, width, height } = selection;

                    // Darken the area outside the selection.

                    context.fillStyle = "rgba(0, 0, 0, 0.55)";

                    context.fillRect(
                        0, 0,
                        canvas.width, y
                    );

                    context.fillRect(
                        0, y + height,
                        canvas.width,
                        canvas.height - y - height
                    );

                    context.fillRect(
                        0, y,
                        x, height
                    );

                    context.fillRect(
                        x + width, y,
                        canvas.width - x - width,
                        height
                    );

                    // Draw the selection boundary.

                    context.strokeStyle = "#60a5fa";
                    context.lineWidth = 2;

                    context.strokeRect(
                        x, y, width, height
                    );

                    // Draw a rule-of-thirds grid.

                    context.strokeStyle =
                        "rgba(255, 255, 255, 0.75)";

                    context.lineWidth = 1;

                    for (let i = 1; i <= 2; i++) {

                        context.beginPath();

                        context.moveTo(
                            x + width * i / 3,
                            y
                        );

                        context.lineTo(
                            x + width * i / 3,
                            y + height
                        );

                        context.stroke();

                        context.beginPath();

                        context.moveTo(
                            x,
                            y + height * i / 3
                        );

                        context.lineTo(
                            x + width,
                            y + height * i / 3
                        );

                        context.stroke();
                    }

                    const box = getOriginalCropBox();

                    status.textContent =
                        "Selected area: " +
                        box.width + " x " +
                        box.height + " px";

                    if (!hasValidSelection()) {
                        status.textContent +=
                            " — Select a larger area.";
                    }
                }

                applyButton.disabled =
                    !hasValidSelection() || dragging;

                applyButton.style.opacity =
                    applyButton.disabled ? "0.45" : "1";
            }

            // Step 7. Handle pointer dragging.

            canvas.addEventListener("pointerdown", (event) => {

                if (
                    dragging ||
                    !event.isPrimary ||
                    event.button !== 0
                ) {
                    return;
                }

                event.preventDefault();

                startPoint = getPointerPosition(event);

                selection = {
                    x: startPoint.x,
                    y: startPoint.y,
                    width: 0,
                    height: 0
                };

                dragging = true;
                activePointer = event.pointerId;

                canvas.setPointerCapture(event.pointerId);

                drawPreview();
            });

            function updateSelection(event) {

                const currentPoint =
                    getPointerPosition(event);

                selection = {
                    x: Math.min(
                        startPoint.x,
                        currentPoint.x
                    ),

                    y: Math.min(
                        startPoint.y,
                        currentPoint.y
                    ),

                    width: Math.abs(
                        currentPoint.x - startPoint.x
                    ),

                    height: Math.abs(
                        currentPoint.y - startPoint.y
                    )
                };
            }

            canvas.addEventListener("pointermove", (event) => {

                if (
                    !dragging ||
                    event.pointerId !== activePointer
                ) {
                    return;
                }

                updateSelection(event);

                drawPreview();
            });

            canvas.addEventListener("pointerup", (event) => {

                if (
                    !dragging ||
                    event.pointerId !== activePointer
                ) {
                    return;
                }

                updateSelection(event);

                dragging = false;
                activePointer = null;

                drawPreview();
            });

            canvas.addEventListener("pointercancel", () => {

                dragging = false;
                activePointer = null;
                startPoint = null;
                selection = null;

                drawPreview();
            });

            // Step 8. Close the dialog and return the result.

            function finish(result, error = null) {

                if (finished) return;

                finished = true;

                if (dialog.open) {
                    dialog.close();
                }

                dialog.remove();

                if (error) {
                    reject(error);
                } else {
                    resolve(result);
                }
            }

            // Reset the current selection.

            resetButton.addEventListener("click", () => {

                startPoint = null;
                selection = null;
                dragging = false;
                activePointer = null;

                drawPreview();
            });

            // Cancel the upload.

            cancelButton.addEventListener("click", () => {
                finish(null);
            });

            dialog.addEventListener("cancel", (event) => {

                event.preventDefault();

                finish(null);
            });

            // Keep the original image.

            skipButton.addEventListener("click", () => {
                finish(file);
            });

            // Step 9. Crop the original-resolution image.

            applyButton.addEventListener("click", () => {

                if (!hasValidSelection()) return;

                const box = getOriginalCropBox();

                applyButton.disabled = true;
                resetButton.disabled = true;
                skipButton.disabled = true;

                status.textContent =
                    "Preparing cropped image...";

                try {

                    const outputCanvas =
                        document.createElement("canvas");

                    outputCanvas.width = box.width;
                    outputCanvas.height = box.height;

                    const outputContext =
                        outputCanvas.getContext("2d");

                    // Preserve a white background.

                    outputContext.fillStyle = "#ffffff";

                    outputContext.fillRect(
                        0,
                        0,
                        box.width,
                        box.height
                    );

                    // Crop using original image coordinates.

                    outputContext.drawImage(
                        image,
                        box.x,
                        box.y,
                        box.width,
                        box.height,
                        0,
                        0,
                        box.width,
                        box.height
                    );

                    // Convert the crop into a new PNG file.

                    outputCanvas.toBlob((blob) => {

                        if (finished) return;

                        if (!blob) {

                            finish(
                                null,
                                new Error(
                                    "Could not create the cropped image."
                                )
                            );

                            return;
                        }

                        const baseName = file.name.replace(
                            /\.[^.]+$/,
                            ""
                        );

                        const croppedFile = new File(
                            [blob],
                            `${baseName}_cropped.png`,
                            {
                                type: "image/png",
                                lastModified: Date.now()
                            }
                        );

                        finish(croppedFile);

                    }, "image/png");

                } catch (error) {

                    finish(null, error);
                }
            });

            // Step 10. Display the crop dialog.

            dialog.append(
                title,
                description,
                canvasContainer,
                status,
                controls
            );

            document.body.appendChild(dialog);

            drawPreview();

            dialog.showModal();
        });

    } finally {

        URL.revokeObjectURL(imageURL);
    }
}