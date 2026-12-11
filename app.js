(() => {
  'use strict';

  // Smooth debounced loading spinner controller for HTML5 videos.
  // Temporarily hides native `controls` while buffering so the browser's built-in
  // dark loading ring never overlaps our custom frosted spinner.
  function bindVideoLoader(videoEl, wrapEl) {
    if (!videoEl || !wrapEl) return { showNow() {}, hideNow() {} };
    let timer = null;
    let safetyTimer = null;
    let controlsSuppressed = false;

    const clearTimers = () => {
      if (timer) { clearTimeout(timer); timer = null; }
      if (safetyTimer) { clearTimeout(safetyTimer); safetyTimer = null; }
    };

    const setLoading = active => {
      if (active) {
        if (!controlsSuppressed && videoEl.controls) {
          controlsSuppressed = true;
          videoEl.controls = false;
        }
        wrapEl.classList.add('is-loading');
        if (!safetyTimer) {
          safetyTimer = setTimeout(() => {
            if (controlsSuppressed) {
              controlsSuppressed = false;
              videoEl.controls = true;
            }
            wrapEl.classList.remove('is-loading');
          }, 8000);
        }
      } else {
        clearTimers();
        wrapEl.classList.remove('is-loading');
        if (controlsSuppressed) {
          controlsSuppressed = false;
          videoEl.controls = true;
        }
      }
    };

    const showSoon = (delay = 120) => {
      if (videoEl.readyState >= 3 && !videoEl.seeking) return;
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => {
        if (videoEl.readyState < 3 || videoEl.seeking) {
          setLoading(true);
        }
      }, delay);
    };

    const hideNow = () => setLoading(false);

    videoEl.addEventListener('play', () => {
      if (videoEl.readyState < 3) setLoading(true);
    });
    videoEl.addEventListener('waiting', () => showSoon(60));
    videoEl.addEventListener('seeking', () => showSoon(80));
    videoEl.addEventListener('stalled', () => showSoon(140));
    videoEl.addEventListener('canplay', hideNow);
    videoEl.addEventListener('canplaythrough', hideNow);
    videoEl.addEventListener('playing', hideNow);
    videoEl.addEventListener('seeked', hideNow);
    videoEl.addEventListener('loadeddata', () => {
      if (!videoEl.seeking) hideNow();
    });
    videoEl.addEventListener('pause', hideNow);
    videoEl.addEventListener('error', hideNow);

    return {
      showNow() { setLoading(true); },
      hideNow
    };
  }

  // Overview video & chapters
  const video = document.getElementById('project-video');
  const projectWrap = document.getElementById('project-video-wrap');
  const projectLoader = bindVideoLoader(video, projectWrap);
  const chapterBtns = [...document.querySelectorAll('.chapter-btn')];

  function jumpToVideo(seconds) {
    const start = () => {
      video.currentTime = seconds;
      video.play().catch(() => video.focus());
    };
    if (video.readyState >= 1) {
      start();
    } else {
      projectLoader.showNow();
      video.addEventListener('loadedmetadata', start, { once: true });
      video.load();
    }
    document.getElementById('video').scrollIntoView({
      behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth',
      block: 'start'
    });
  }

  function updateActiveChapter(time) {
    chapterBtns.forEach(btn => {
      const start = Number(btn.dataset.seek);
      const end = Number(btn.dataset.end);
      btn.classList.toggle('active', time >= start - 0.1 && time < end);
    });
  }

  chapterBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      const t = Number(btn.dataset.seek);
      updateActiveChapter(t);
      jumpToVideo(t);
    });
  });

  if (video) {
    video.addEventListener('timeupdate', () => updateActiveChapter(video.currentTime));
  }

  // DriveVerse x DriveForge unified front 3-camera comparison showcase (2 scenes)
  const clips = {
    cutin: {
      video: 'assets/df-cutin-compare3.mp4?v=20261210-v8',
      poster: 'assets/df-cutin-compare3.webp?v=20261210-v8',
      label: 'DriveForge-PAV-AR front three-camera comparison on an urban cut-in PAV scenario',
      caption: '<strong>PAV / DriveForge-PAV-AR (Urban Cut-In):</strong> Synchronized front 3-camera comparison &mdash; Reference Policy (GPT-6.2 Astra) vs. DriveMA-2B.'
    },
    night: {
      video: 'assets/df-night-compare3.mp4?v=20261210-v8',
      poster: 'assets/df-night-compare3.webp?v=20261210-v8',
      label: 'DriveForge-PAV-AR front three-camera comparison on a nighttime urban PAV street',
      caption: '<strong>PAV / DriveForge-PAV-AR (Night Street):</strong> Synchronized front 3-camera comparison &mdash; Reference Policy (GPT-6.2 Astra) vs. DriveMA-2B.'
    }
  };

  let currentScene = 'cutin';
  const sceneBtns = [...document.querySelectorAll('[data-scene]')];
  const showcaseVideo = document.getElementById('showcase-video');
  const showcaseWrap = document.getElementById('showcase-video-wrap');
  const showcaseCaption = document.getElementById('showcase-caption');
  const showcasePanel = document.getElementById('showcase-panel');
  const showcaseLoader = bindVideoLoader(showcaseVideo, showcaseWrap);

  // In-memory Blob URL cache for zero-latency tab switching
  const prefetchedBlobs = {};
  function prefetchClip(key) {
    const item = clips[key];
    if (!item || prefetchedBlobs[key]) return;
    prefetchedBlobs[key] = 'pending';
    const img = new Image();
    img.src = item.poster;
    fetch(item.video, { credentials: 'same-origin' })
      .then(res => (res.ok ? res.blob() : null))
      .then(blob => {
        if (blob) {
          prefetchedBlobs[key] = URL.createObjectURL(blob);
        } else {
          delete prefetchedBlobs[key];
        }
      })
      .catch(() => { delete prefetchedBlobs[key]; });
  }

  // Warm the secondary scene after initial showcase clip is ready (or idle fallback)
  if (showcaseVideo) {
    const warmSecondary = () => {
      const idle = window.requestIdleCallback || (fn => setTimeout(fn, 400));
      idle(() => prefetchClip('night'));
    };
    showcaseVideo.addEventListener('canplaythrough', warmSecondary, { once: true });
    window.addEventListener('load', () => setTimeout(() => prefetchClip('night'), 1400), { once: true });
  }

  function updateShowcase(autoplay = false) {
    const item = clips[currentScene];
    if (!item || !showcaseVideo) return;
    sceneBtns.forEach(btn => {
      const active = btn.dataset.scene === currentScene;
      btn.setAttribute('aria-selected', String(active));
      btn.tabIndex = active ? 0 : -1;
    });
    showcasePanel.setAttribute('aria-labelledby', `scene-${currentScene}`);

    const cachedUrl = typeof prefetchedBlobs[currentScene] === 'string' && prefetchedBlobs[currentScene] !== 'pending'
      ? prefetchedBlobs[currentScene]
      : null;
    const nextSrc = cachedUrl || item.video;

    const wasPlaying = !showcaseVideo.paused;
    showcaseVideo.pause();
    showcaseVideo.poster = item.poster;
    showcaseVideo.setAttribute('aria-label', item.label);
    if (!cachedUrl) showcaseLoader.showNow();

    const source = showcaseVideo.querySelector('source');
    if (source) {
      source.src = nextSrc;
    } else {
      showcaseVideo.src = nextSrc;
    }
    showcaseVideo.load();
    if (autoplay || wasPlaying) {
      showcaseVideo.play().catch(() => {});
    }
    showcaseCaption.innerHTML = item.caption;
  }

  sceneBtns.forEach(btn => btn.addEventListener('click', () => {
    if (btn.dataset.scene === currentScene) return;
    currentScene = btn.dataset.scene;
    updateShowcase(true);
  }));

  const tablist = document.querySelector('#showcase [role=tablist]');
  if (tablist && sceneBtns.length) {
    tablist.addEventListener('keydown', event => {
      const idx = sceneBtns.indexOf(document.activeElement);
      if (idx < 0) return;
      let next;
      if (event.key === 'ArrowRight') next = (idx + 1) % sceneBtns.length;
      if (event.key === 'ArrowLeft') next = (idx + sceneBtns.length - 1) % sceneBtns.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = sceneBtns.length - 1;
      if (next !== undefined) {
        event.preventDefault();
        sceneBtns[next].focus();
        sceneBtns[next].click();
      }
    });
  }

  // Copy BibTeX
  const copyBtn = document.getElementById('copy-bibtex');
  const bibtexCode = document.getElementById('bibtex-code');
  if (copyBtn && bibtexCode) {
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(bibtexCode.textContent);
        copyBtn.textContent = 'Copied!';
        setTimeout(() => { copyBtn.textContent = 'Copy citation'; }, 1800);
      } catch {
        copyBtn.textContent = 'Select & copy';
      }
    });
  }

  // Optional dynamic paper/code URLs from content.js
  const config = window.DRIVEVERSE || {};
  for (const [id, url, label] of [
    ['paper-resource', config.paperUrl, 'Paper (arXiv)'],
    ['code-resource', config.codeUrl, 'Code & Benchmark']
  ]) {
    if (url && /^https?:\/\//i.test(url)) {
      const link = document.getElementById(id);
      link.href = url;
      link.target = '_blank';
      link.rel = 'noopener';
      link.removeAttribute('aria-disabled');
      link.querySelector('span').textContent = label;
    }
  }

  // Active nav highlight
  if ('IntersectionObserver' in window) {
    const sections = ['video', 'framework', 'showcase', 'results', 'bibtex']
      .map(id => document.getElementById(id))
      .filter(Boolean);
    const navLinks = [...document.querySelectorAll('.nav-links a')];
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          navLinks.forEach(link => link.classList.toggle('current', link.hash === '#' + entry.target.id));
        }
      });
    }, { rootMargin: '-15% 0px -65% 0px' });
    sections.forEach(sec => observer.observe(sec));
  }
})();
