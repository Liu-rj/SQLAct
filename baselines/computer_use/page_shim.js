// What a page screenshot cannot show, made usable for an agent that works from screenshots and mouse clicks.
//
// 1. Drop-down lists. Chromium shows a drop-down <select>'s options in a separate native window. In the runner's
//    headless browser that window is painted in the wrong place of a page screenshot, and mouse events sent to
//    the page never reach it (in both headless modes), so options could only be picked with
//    the keyboard. This script draws the list in the page instead, directly under the control as in an ordinary
//    browser: a click opens it, a click on an option picks it and fires the same input and change events, a
//    click elsewhere or Escape closes it. Keyboard use of the control is unchanged while the list is closed.
//    List boxes (multiple, or size > 1) are already drawn in the page and are left alone. The list is removed
//    from the page whenever it closes.
// 2. Page dialogs (alert, confirm, prompt), when window.__computerUseAcceptDialogs is set. A native dialog never
//    appears in a screenshot and blocks the page until some DevTools client answers it; the runner's own
//    connection would dismiss it first. They are answered here as a user pressing OK would (confirm: true,
//    prompt: its default text), and their text is passed to the driver through a marked console message, which
//    the driver reports to the model.
// Nothing else in the page is changed.
(() => {
  if (!window.__computerUseAcceptDialogs || window.__computerUseDialogShim) return;
  window.__computerUseDialogShim = true;
  const report = (type, message) => {
    try {
      console.debug('__computer_use_dialog__' + JSON.stringify({ type, message: String(message ?? '') }));
    } catch (error) { /* reporting must never break the page */ }
  };
  window.alert = (message) => { report('alert', message); };
  window.confirm = (message) => { report('confirm', message); return true; };
  window.prompt = (message, value) => { report('prompt', message); return value === undefined ? '' : String(value); };
})();

(() => {
  if (window.__computerUseSelectShim) return;
  window.__computerUseSelectShim = true;
  const MARK = 'data-computer-use-select-list';
  let open = null; // {select, list, rows: [{node, option, disabled}], active}

  const isDropDown = (el) =>
    el instanceof HTMLSelectElement && !el.multiple && !(el.size > 1) && !el.disabled;
  const realTarget = (event) => (event.composedPath && event.composedPath()[0]) || event.target;
  const dropDownOf = (node) => {
    const el = node instanceof Element ? node.closest('select') : null;
    return el && isDropDown(el) ? el : null;
  };

  function close() {
    if (open) {
      open.list.remove();
      open = null;
    }
  }

  function highlight(index) {
    if (!open) return;
    open.active = index;
    for (const row of open.rows) {
      const on = row.option.index === index;
      row.node.style.background = on ? '#1a73e8' : 'transparent';
      row.node.style.color = on ? '#ffffff' : row.disabled ? '#9e9e9e' : '#000000';
    }
    const current = open.rows.find((row) => row.option.index === index);
    if (current) current.node.scrollIntoView({ block: 'nearest' });
  }

  function choose(select, option) {
    const changed = select.selectedIndex !== option.index;
    close();
    if (!select.isConnected) return;
    select.focus();
    if (changed) {
      select.selectedIndex = option.index;
      select.dispatchEvent(new Event('input', { bubbles: true }));
      select.dispatchEvent(new Event('change', { bubbles: true }));
    }
  }

  function show(select) {
    close();
    const rect = select.getBoundingClientRect();
    const style = getComputedStyle(select);
    const list = document.createElement('div');
    list.setAttribute(MARK, '');
    list.setAttribute('role', 'listbox');
    const base =
      'all: initial; box-sizing: border-box; display: block; font-family: ' + style.fontFamily +
      '; font-size: ' + style.fontSize + '; line-height: 1.35;';
    const left = Math.max(0, rect.left);
    list.style.cssText =
      base + 'position: fixed; z-index: 2147483647; background: #ffffff; color: #000000;' +
      'border: 1px solid #767676; box-shadow: 0 2px 6px rgba(0,0,0,.3); overflow-y: auto; overflow-x: hidden;' +
      'left: ' + left + 'px; min-width: ' + rect.width + 'px; max-width: ' +
      Math.max(rect.width, window.innerWidth - left - 4) + 'px;';
    const rows = [];
    const addRow = (option, indent, groupDisabled) => {
      const disabled = option.disabled || groupDisabled;
      const node = document.createElement('div');
      node.setAttribute('role', 'option');
      node.textContent = option.label || option.text || ' ';
      node.style.cssText =
        base + 'padding: 1px ' + (6 + indent) + 'px; white-space: nowrap; cursor: default;';
      node.addEventListener('mousemove', () => { if (!disabled) highlight(option.index); });
      node.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (!disabled) choose(select, option);
      });
      list.appendChild(node);
      rows.push({ node, option, disabled });
    };
    for (const child of select.children) {
      if (child instanceof HTMLOptGroupElement) {
        const header = document.createElement('div');
        header.textContent = child.label;
        header.style.cssText = base + 'padding: 1px 6px; font-weight: bold; font-style: italic; white-space: nowrap;';
        list.appendChild(header);
        for (const option of child.children) {
          if (option instanceof HTMLOptionElement) addRow(option, 12, child.disabled);
        }
      } else if (child instanceof HTMLOptionElement) {
        addRow(child, 0, false);
      }
    }
    // Inside an open modal <dialog> when the control is in one (everything outside it is inert).
    (select.closest('dialog[open]') || document.documentElement).appendChild(list);
    const below = window.innerHeight - rect.bottom - 4;
    const above = rect.top - 4;
    const wanted = list.scrollHeight + 2;
    if (wanted <= below || below >= above) {
      list.style.top = rect.bottom + 'px';
      list.style.maxHeight = Math.max(40, below) + 'px';
    } else {
      list.style.maxHeight = Math.max(40, above) + 'px';
      list.style.top = Math.max(0, rect.top - Math.min(wanted, above)) + 'px';
    }
    open = { select, list, rows, active: select.selectedIndex };
    highlight(select.selectedIndex);
  }

  function step(delta) {
    const usable = open.rows.filter((row) => !row.disabled);
    if (!usable.length) return;
    let at = usable.findIndex((row) => row.option.index === open.active);
    at = Math.min(usable.length - 1, Math.max(0, at + delta));
    highlight(usable[at].option.index);
  }

  document.addEventListener('mousedown', (event) => {
    const target = realTarget(event);
    if (open && target instanceof Node && open.list.contains(target)) {
      event.preventDefault(); // keep the focus on the control
      return;
    }
    const select = dropDownOf(target);
    if (select && event.button === 0) {
      event.preventDefault(); // the native list stays closed
      select.focus();
      if (open && open.select === select) close();
      else show(select);
      return;
    }
    close();
  }, true);

  document.addEventListener('keydown', (event) => {
    if (open) {
      if (event.key === 'Escape') {
        event.preventDefault();
        close();
      } else if (event.key === 'Tab') {
        close();
      } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        event.preventDefault();
        step(event.key === 'ArrowDown' ? 1 : -1);
      } else if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        const row = open.rows.find((item) => item.option.index === open.active);
        if (row && !row.disabled) choose(open.select, row.option);
        else close();
      } else {
        close(); // letters and other keys act on the control itself, as with the list closed
      }
      return;
    }
    // The keys that open the native list (Space, F4, Alt+Up/Down) open this one instead.
    const select = dropDownOf(realTarget(event));
    if (select && (event.key === ' ' || event.key === 'F4' ||
        (event.altKey && (event.key === 'ArrowDown' || event.key === 'ArrowUp')))) {
      event.preventDefault();
      show(select);
    }
  }, true);

  window.addEventListener('scroll', (event) => {
    if (open && !(event.target instanceof Node && open.list.contains(event.target))) close();
  }, true);
  window.addEventListener('resize', close);
  window.addEventListener('pagehide', close);
})();
