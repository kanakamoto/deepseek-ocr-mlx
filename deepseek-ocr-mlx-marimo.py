import marimo

__generated_with = "0.17.2"
app = marimo.App(
    width="medium",
    layout_file="layouts/deepseek-ocr-mlx-marimo.slides.json",
)


@app.cell
def _():
    from pathlib import Path
    import os

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return Path, os


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _():
    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config
    return apply_chat_template, generate, load, load_config


@app.cell
def _(load, load_config):
    # Load the model
    model_path = "mlx-community/DeepSeek-OCR-8bit"
    model, processor = load(model_path)
    config = load_config(model_path)
    return config, model, processor


@app.function
def pdf_to_images(pdf_path):
    from pdf2image import convert_from_path
    images = convert_from_path(pdf_path)
    return images


@app.cell
def _(apply_chat_template, config, generate, model, processor):
    def run_ocr(image, prompt="Convert the document to markdown."):
        # Apply chat template
        formatted_prompt = apply_chat_template(
            processor, config, prompt, num_images=1
        )
        # Generate output
        output = generate(
            model=model,
            processor=processor,
            prompt=formatted_prompt,
            image=[image],
            verbose=True,
            temperature=0.01,
            max_tokens=1024,
            repetition_penalty=1.0,
        )
        return output.text
    return (run_ocr,)


@app.cell
def _(Path, mo):
    file_browser = mo.ui.file_browser(
        initial_path=Path("./pdfs"),
        multiple=False,
    )
    mo.vstack([file_browser])
    return (file_browser,)


@app.cell
def _(file_browser, mo):
    button = mo.ui.run_button(label="Run OCR")

    if file_browser.path(index=0) is None:
        button_ui =mo.md("Please select a PDF file.")
    else:
        print("PDF selected:", file_browser.path(index=0))
        button_ui = button

    button_ui
    return (button,)


@app.cell
def _(button, file_browser, mo, os, run_ocr):
    text = None
    if button.value:
        images = pdf_to_images(str(file_browser.path(index=0)))
        # prompt = "Convert the document to markdown."

        docs = []
        for pdf_image in mo.status.progress_bar(
            images,
            title="Running OCR on pages",
            subtitle="Please wait",
            show_eta=True,
            show_rate=True,
        ):
            doc = run_ocr(pdf_image)
            docs.append(doc)

        filename = file_browser.path(index=0).name[:-4] + ".md"
        with open(os.path.join("kitei_md", filename), "w") as f:
            f.write("".join(docs))

        text = mo.vstack([
            mo.md(f"**Markdown file saved as {filename}.**"),
            mo.md("".join(docs)),
        ])
    text
    return


@app.cell
def _():
    from tqdm.notebook import tqdm
    import time

    for _ in tqdm(range(100)):
        time.sleep(0.1)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
