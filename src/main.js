import './style.css';

const root = new URL(import.meta.env.BASE_URL, document.baseURI);
const fileInput = document.querySelector('#file');
const photoCard = document.querySelector('.photo-card');
const preview = document.querySelector('#preview');
const enlargePhoto = document.querySelector('#enlarge-photo');
const status = document.querySelector('#status');
const progress = document.querySelector('#progress');
const predictions = document.querySelector('#predictions');
const backend = document.querySelector('#backend');
const retry = document.querySelector('#retry');
const examples = document.querySelector('#examples');
const examplesDialog = document.querySelector('.examples-dialog');
const chooseExample = document.querySelector('#choose-example');
const aboutDialog = document.querySelector('.about-dialog');
const photoDialog = document.querySelector('.photo-preview');
const dialogImage = photoDialog.querySelector('.photo-preview-image');
const dialogCaption = photoDialog.querySelector('.photo-preview-caption');
const formatMB = bytes => (bytes / 1_000_000).toFixed(1);

let worker;
let currentId = 0;
let previewUrl;
let photoReady = false;
let latestFile;
let selectedExample;
let lastAnnouncement = 0;

function exampleUrl(label) {
  return new URL(`example_dogs/${encodeURIComponent(label.replaceAll(' ', '').toLowerCase())}.jpg`, root);
}

function formatConfidence(confidence) {
  const percent = 100 * confidence;
  if (percent > 99.99) return '>99.99%';
  if (percent > 0 && percent < 0.01) return '<0.01%';
  return `${percent.toFixed(2)}%`;
}

function openPhoto(src, caption, selected = false) {
  dialogCaption.textContent = caption;
  dialogCaption.hidden = selected;
  dialogImage.src = src;
  photoDialog.classList.toggle('photo-preview--selected', selected);
  photoDialog.showModal();
}

function collapseExamples() {
  if (!chooseExample.hidden) return;
  const moveFocus = examples.contains(document.activeElement);
  const inlineExamples = examples.parentElement;
  examplesDialog.append(examples);
  inlineExamples.hidden = true;
  chooseExample.hidden = false;
  if (moveFocus) chooseExample.focus();
}

function showSelectedPhoto() {
  if (photoReady && preview.complete && preview.naturalWidth) enlargePhoto.hidden = false;
}

function predictionPhoto(label) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'prediction-photo';
  button.setAttribute('aria-label', `Enlarge ${label} photo`);
  button.setAttribute('aria-haspopup', 'dialog');

  const thumbnail = document.createElement('img');
  thumbnail.className = 'prediction-thumbnail';
  thumbnail.src = exampleUrl(label);
  thumbnail.alt = '';
  thumbnail.loading = 'lazy';

  const popover = document.createElement('span');
  popover.className = 'photo-popover';
  popover.setAttribute('aria-hidden', 'true');
  const enlarged = thumbnail.cloneNode();
  enlarged.removeAttribute('class');
  popover.append(enlarged);
  button.append(thumbnail, popover);

  button.addEventListener('pointerleave', () => { delete button.dataset.previewDismissed; });
  button.addEventListener('click', () => {
    button.dataset.previewDismissed = '';
    openPhoto(thumbnail.src, label);
  });
  return button;
}

function render(results) {
  const rows = results.map(({ label, confidence }) => {
    const row = document.createElement('li');
    const name = document.createElement('strong');
    name.textContent = label;
    const value = document.createElement('span');
    value.textContent = formatConfidence(confidence);
    row.append(predictionPhoto(label), name, value);
    return row;
  });
  predictions.replaceChildren(...rows);
  predictions.hidden = false;
}

function showFailure(message, canRetry = true) {
  status.dataset.state = 'error';
  status.textContent = message;
  progress.hidden = true;
  retry.hidden = !canRetry;
}

function createWorker() {
  const instance = new Worker(new URL('./classifier-worker.js', import.meta.url), { type: 'module' });
  instance.addEventListener('error', () => {
    instance.terminate();
    worker = undefined;
    showFailure('The classifier could not start. Try again or open the app in a current browser.');
  });
  instance.addEventListener('message', ({ data: { id, error, canRetry, result, phase, received, total, source } }) => {
    if (id !== currentId) return;
    if (error) {
      showFailure(error, canRetry);
      return;
    }
    if (phase === 'photo-ready') {
      photoReady = true;
      collapseExamples();
      showSelectedPhoto();
      return;
    }
    if (phase === 'download') {
      progress.hidden = false;
      progress.max = total;
      progress.value = received;
      if (received === 0 || received === total || performance.now() - lastAnnouncement > 700) {
        status.textContent = `Downloading model · ${formatMB(received)} of ${formatMB(total)} MB`;
        lastAnnouncement = performance.now();
      }
      return;
    }
    progress.hidden = true;
    const messages = {
      preprocessing: 'Preparing your photo…',
      'checking-cache': 'Checking for a saved model…',
      initializing: source === 'IndexedDB' ? 'Starting the saved model…' : 'Starting the model…',
      classifying: 'Classifying your photo…',
      fallback: 'Trying another way to run the model…',
    };
    if (phase) status.textContent = messages[phase];
    if (result) {
      render(result.predictions);
      status.textContent = 'Five most likely breeds';
      backend.textContent = `Runtime: ${result.metrics.backend === 'webgpu' ? 'WebGPU' : 'WebAssembly'}`;
      backend.hidden = false;
    }
  });
  return instance;
}

function reset() {
  if (photoDialog.open) photoDialog.close();
  delete status.dataset.state;
  predictions.hidden = true;
  backend.hidden = true;
  retry.hidden = true;
  progress.hidden = true;
}

function classify(file, exampleButton) {
  if (!file) return;
  currentId++;
  latestFile = file;
  selectedExample?.setAttribute('aria-pressed', 'false');
  selectedExample = exampleButton;
  selectedExample?.setAttribute('aria-pressed', 'true');
  reset();
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  photoReady = false;
  enlargePhoto.hidden = true;
  preview.removeAttribute('src');
  if (file.size > 24 * 1024 * 1024) {
    showFailure('Choose a JPEG or PNG under 24 MiB.', false);
    return;
  }
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  status.textContent = 'Preparing your photo…';
  try {
    worker ??= createWorker();
    worker.postMessage({ id: currentId, file, root: root.href });
  } catch {
    showFailure('The classifier could not start. Open the app in a current browser.');
  }
}

fileInput.addEventListener('change', () => {
  classify(fileInput.files[0]);
  fileInput.value = '';
});
preview.addEventListener('load', showSelectedPhoto);
enlargePhoto.addEventListener('click', () => openPhoto(preview.src, 'Selected photo', true));
chooseExample.addEventListener('click', () => examplesDialog.showModal());
for (const button of document.querySelectorAll('#about-button, .photo-about')) {
  button.addEventListener('click', () => aboutDialog.showModal());
}
for (const dialog of [aboutDialog, photoDialog, examplesDialog]) {
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
}
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape' || document.querySelector('dialog[open]')) return;
  const hovered = predictions.querySelector('.prediction-photo:hover');
  if (hovered) hovered.dataset.previewDismissed = '';
});
retry.addEventListener('click', () => classify(latestFile, selectedExample));
photoCard.addEventListener('dragover', event => {
  event.preventDefault();
  photoCard.classList.add('dragging');
});
photoCard.addEventListener('dragleave', event => {
  if (!photoCard.contains(event.relatedTarget)) photoCard.classList.remove('dragging');
});
photoCard.addEventListener('drop', event => {
  event.preventDefault();
  photoCard.classList.remove('dragging');
  classify(event.dataTransfer.files[0]);
});

for (const label of ['Beagle', 'Dalmatian', 'Shiba Inu']) {
  const button = document.createElement('button');
  button.type = 'button';
  button.setAttribute('aria-pressed', 'false');
  const image = document.createElement('img');
  image.src = exampleUrl(label);
  image.alt = '';
  const caption = document.createElement('span');
  caption.textContent = label;
  button.append(image, caption);
  button.addEventListener('click', async () => {
    collapseExamples();
    if (examplesDialog.open) examplesDialog.close();
    const id = ++currentId;
    reset();
    status.textContent = 'Opening the example photo…';
    try {
      const response = await fetch(exampleUrl(label));
      if (!response.ok) throw new Error();
      const file = await response.blob();
      if (id === currentId) classify(file, button);
    } catch {
      if (id === currentId) showFailure('That example could not be opened. Try again or choose a photo.', false);
    }
  });
  examples.append(button);
}
