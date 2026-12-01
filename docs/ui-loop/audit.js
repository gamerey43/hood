/* HOOD ui-loop audit — run through the browser preview's evaluate tool.
   Returns a JSON report: overflow, contrast, small text, unlabeled controls,
   small targets and clipped content. No dependencies, no network. */
(() => {
  const report = {
    viewport: { width: window.innerWidth, height: window.innerHeight },
    overflow: [],
    contrast: [],
    smallText: [],
    unlabeled: [],
    smallTargets: [],
    clipped: [],
    emptyCanvases: [],
  };

  const parseColor = (input) => {
    const match = String(input).match(/rgba?\(([^)]+)\)/);
    if (!match) return null;
    const parts = match[1].split(',').map((value) => parseFloat(value.trim()));
    return { r: parts[0], g: parts[1], b: parts[2], a: parts.length > 3 ? parts[3] : 1 };
  };
  const luminance = ({ r, g, b }) => {
    const channel = (value) => {
      const srgb = value / 255;
      return srgb <= 0.03928 ? srgb / 12.92 : Math.pow((srgb + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
  };
  const ratio = (foreground, background) => {
    const a = luminance(foreground);
    const b = luminance(background);
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
  };
  const blend = (foreground, background) => {
    const alpha = foreground.a === undefined ? 1 : foreground.a;
    return {
      r: Math.round(foreground.r * alpha + background.r * (1 - alpha)),
      g: Math.round(foreground.g * alpha + background.g * (1 - alpha)),
      b: Math.round(foreground.b * alpha + background.b * (1 - alpha)),
      a: 1,
    };
  };
  const effectiveBackground = (element) => {
    let node = element;
    while (node && node.nodeType === 1) {
      const color = parseColor(getComputedStyle(node).backgroundColor);
      if (color && color.a > 0.05) return blend(color, { r: 11, g: 12, b: 14 });
      node = node.parentElement;
    }
    return { r: 11, g: 12, b: 14 };
  };
  const describe = (element) => {
    const id = element.id ? `#${element.id}` : '';
    const classes = element.className && typeof element.className === 'string'
      ? `.${element.className.trim().split(/\s+/).slice(0, 2).join('.')}`
      : '';
    return `${element.tagName.toLowerCase()}${id}${classes}`;
  };

  // horizontal overflow
  if (document.documentElement.scrollWidth > window.innerWidth + 1) {
    report.overflow.push({ element: 'document', scrollWidth: document.documentElement.scrollWidth });
  }
  document.querySelectorAll('body *').forEach((element) => {
    const style = getComputedStyle(element);
    if (style.position === 'fixed' || style.display === 'none') return;
    if (element.clientWidth > 0 && element.scrollWidth > element.clientWidth + 2 && style.overflowX === 'visible') {
      report.overflow.push({ element: describe(element), client: element.clientWidth, scroll: element.scrollWidth });
    }
  });

  const textNodes = [];
  document.querySelectorAll('body *').forEach((element) => {
    const style = getComputedStyle(element);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) return;
    const own = Array.from(element.childNodes)
      .filter((node) => node.nodeType === 3)
      .map((node) => node.textContent.trim())
      .join(' ')
      .trim();
    if (!own) return;
    textNodes.push({ element, text: own, style });
  });

  textNodes.forEach(({ element, text, style }) => {
    const size = parseFloat(style.fontSize);
    if (size < 12) {
      report.smallText.push({ element: describe(element), px: size, text: text.slice(0, 40) });
    }
    const foreground = parseColor(style.color);
    if (!foreground) return;
    let opacity = 1;
    let node = element;
    while (node && node.nodeType === 1) {
      opacity *= parseFloat(getComputedStyle(node).opacity || '1');
      node = node.parentElement;
    }
    const background = effectiveBackground(element);
    const blended = blend({ ...foreground, a: foreground.a * opacity }, background);
    const weight = Number(style.fontWeight) || 400;
    const large = size >= 24 || (size >= 18.66 && weight >= 700);
    const value = ratio(blended, background);
    if (value + 0.01 < (large ? 3 : 4.5)) {
      report.contrast.push({ element: describe(element), ratio: +value.toFixed(2), px: size, text: text.slice(0, 40) });
    }
  });

  document.querySelectorAll('button, a[href], input, select, textarea, [role="switch"], [role="button"]').forEach((element) => {
    const style = getComputedStyle(element);
    if (style.display === 'none' || style.visibility === 'hidden') return;
    const name = (element.getAttribute('aria-label') || element.textContent || element.value || '').trim();
    if (!name) report.unlabeled.push({ element: describe(element) });
    const rect = element.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0 && (rect.height < 24 || rect.width < 16)) {
      report.smallTargets.push({ element: describe(element), width: Math.round(rect.width), height: Math.round(rect.height) });
    }
    if (element.tagName !== 'INPUT' && element.tagName !== 'SELECT' && element.tagName !== 'TEXTAREA') {
      if (element.scrollWidth > element.clientWidth + 2) {
        report.clipped.push({ element: describe(element), client: element.clientWidth, scroll: element.scrollWidth });
      }
    }
  });

  document.querySelectorAll('canvas').forEach((canvas) => {
    try {
      const context = canvas.getContext('2d');
      const data = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let painted = 0;
      for (let index = 3; index < data.length; index += 40) {
        if (data[index] > 0) painted += 1;
      }
      if (painted === 0) report.emptyCanvases.push({ canvas: describe(canvas) });
    } catch (error) {
      report.emptyCanvases.push({ canvas: describe(canvas), error: String(error.message) });
    }
  });

  return JSON.stringify(report, null, 2);
})();
