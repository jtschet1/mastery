/* Study app: flashcards with spaced repetition, plus a coding workspace.
 *
 * Data comes from cards.js (window.DECKS, built by build_cards.py). Progress
 * lives in localStorage and, when the page is served by serve.py, is also
 * synced to textbook/flashcards/progress.json so it survives a cleared browser
 * and is shared between addresses. Plain script, no dependencies, so the page
 * also works opened straight from disk (minus running code and file sync).
 */
(function () {
  "use strict";

  var DECKS = window.DECKS || [];
  var TOKEN = window.RUNNER_TOKEN || null;  // set only when served by serve.py
  var view = document.getElementById("view");
  var DAY = 86400000, ROLLOVER = 4 * 3600000;  // a study "day" starts at 4am

  // ============================ small helpers ==============================
  function h(tag, attrs) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v == null || v === false) { return; }
        if (k === "class") { node.className = v; }
        else if (k === "text") { node.textContent = v; }
        else if (k === "html") { node.innerHTML = v; }
        else if (k.slice(0, 2) === "on") { node.addEventListener(k.slice(2), v); }
        else { node.setAttribute(k, v === true ? "" : v); }
      });
    }
    for (var i = 2; i < arguments.length; i++) { add(node, arguments[i]); }
    return node;
  }
  function add(node, child) {
    if (child == null || child === false) { return; }
    if (Array.isArray(child)) { child.forEach(function (c) { add(node, c); }); return; }
    node.appendChild(typeof child === "object" ? child : document.createTextNode(String(child)));
  }
  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; });
  }
  function plural(n, word, many) { return n + " " + (n === 1 ? word : (many || word + "s")); }
  function dayStart(t) { var d = new Date(t - ROLLOVER); d.setHours(0, 0, 0, 0); return d.getTime() + ROLLOVER; }
  function dayKey(t) {
    var d = new Date(t - ROLLOVER);
    return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
  }
  function fmtIvl(days) {
    if (days < 1) { return "10m"; }
    if (days < 30) { return Math.round(days) + "d"; }
    if (days < 365) { return (days / 30).toFixed(1).replace(/\.0$/, "") + "mo"; }
    return (days / 365).toFixed(1).replace(/\.0$/, "") + "y";
  }
  function fmtWhen(t) {
    var days = Math.round((dayStart(t) - dayStart(Date.now())) / DAY);
    if (days <= 0) { return "today"; }
    if (days === 1) { return "tomorrow"; }
    return "in " + fmtIvl(days);
  }
  function fmtDuration(ms) {
    var s = Math.round(ms / 1000);
    return s < 60 ? s + "s" : Math.floor(s / 60) + "m " + String(s % 60).padStart(2, "0") + "s";
  }
  var ICON = {
    sun: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
    moon: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/></svg>',
    book: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M4 5a2 2 0 0 1 2-2h13v16H6a2 2 0 0 0-2 2z"/><path d="M4 19a2 2 0 0 1 2-2h13"/></svg>',
    play: '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M7 4.5v15l12-7.5z"/></svg>',
    stop: '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>',
    cards: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><rect x="3" y="6" width="14" height="14" rx="2"/><path d="M7 3h12a2 2 0 0 1 2 2v12"/></svg>',
    check: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M9 11l3 3 8-8"/><path d="M20 12v6a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h9"/></svg>',
    code: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="m8 7-5 5 5 5M16 7l5 5-5 5"/></svg>'
  };
  function icon(name) { return h("span", { html: ICON[name], style: "display:inline-flex" }); }

  var toastTimer;
  function toast(msg) {
    var old = document.querySelector(".toast");
    if (old) { old.remove(); }
    var t = h("div", { class: "toast", role: "status", text: msg });
    document.body.appendChild(t);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.remove(); }, 2200);
  }

  // ============================ Python highlighting ========================
  var KW = new Set("and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case".split(" "));
  var CONST = new Set(["True", "False", "None"]);
  var BUILTIN = new Set("print len range enumerate zip map filter sum min max abs int float str list dict set tuple bool type isinstance super open sorted reversed round any all iter next getattr setattr hasattr repr format input vars object Exception ValueError TypeError KeyError".split(" "));
  var TOKEN_RE = /(#[^\n]*)|((?:\b[rRbBuUfF]{1,2})?(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))|(@[A-Za-z_][\w.]*)|(\b(?:0[xX][\da-fA-F_]+|\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?j?)\b|\B\.\d+\b)|([A-Za-z_]\w*)/g;
  function highlight(code) {
    var out = "", last = 0, prev = "", m;
    TOKEN_RE.lastIndex = 0;
    while ((m = TOKEN_RE.exec(code))) {
      out += esc(code.slice(last, m.index));
      var text = m[0], cls = "";
      if (m[1]) { cls = "com"; }
      else if (m[2]) { cls = "str"; }
      else if (m[3]) { cls = "dec"; }
      else if (m[4]) { cls = "num"; }
      else {
        if (KW.has(text)) { cls = "kw"; }
        else if (CONST.has(text)) { cls = "const"; }
        else if (text === "self" || text === "cls") { cls = "self"; }
        else if (prev === "def" || prev === "class") { cls = "fn"; }
        else if (BUILTIN.has(text)) { cls = "bi"; }
        else if (code[TOKEN_RE.lastIndex] === "(") { cls = "fn"; }
        prev = text;
      }
      out += cls ? '<span class="tk-' + cls + '">' + esc(text) + "</span>" : esc(text);
      last = TOKEN_RE.lastIndex;
      if (!text.length) { TOKEN_RE.lastIndex++; }
    }
    return out + esc(code.slice(last));
  }

  // ============================ rich text ==================================
  // Card and problem text is plain text with paragraphs, "- " / "1. " lists
  // and ``` code blocks (see build_cards.py), plus two things that help a card
  // teach: ```math blocks (a formula, shown large) and "Figure: file | caption" lines.
  var FIGURE = /^Figure:\s*(\S+)\s*\|\s*(.*)$/;
  var LIST_ITEM = /^\s*(?:([-*•])|(\d{1,2})[.)])\s+/;
  function rich(text, extra) {
    var root = h("div", { class: "rich" + (extra ? " " + extra : "") });
    var lines = String(text || "").split("\n"), i = 0;
    while (i < lines.length) {
      if (/^\s*```/.test(lines[i])) {
        var code = [], lang = lines[i].replace(/^\s*```/, "").trim().toLowerCase();
        i++;
        while (i < lines.length && !/^\s*```/.test(lines[i])) { code.push(lines[i]); i++; }
        i++;
        if (lang === "math") { root.appendChild(h("pre", { class: "math", text: code.join("\n") })); continue; }
        var pre = h("pre", { class: "code" });
        pre.innerHTML = highlight(code.join("\n"));
        root.appendChild(pre);
        continue;
      }
      if (!lines[i].trim()) { i++; continue; }
      var fig = FIGURE.exec(lines[i].trim());
      if (fig) {
        root.appendChild(h("figure", { class: "fig" },
          h("a", { href: encodeURI(fig[1]), target: "_blank", rel: "noopener", title: "Open the figure full size", onclick: function (e) { e.stopPropagation(); } },
            h("img", { src: encodeURI(fig[1]), alt: fig[2] || "Figure", loading: "lazy" })),
          fig[2] ? h("figcaption", { text: fig[2] }) : null));
        i++;
        continue;
      }
      var m = LIST_ITEM.exec(lines[i]);
      if (m) {
        var list = h(m[2] ? "ol" : "ul");
        if (m[2] && m[2] !== "1") { list.setAttribute("start", m[2]); }
        while (i < lines.length && LIST_ITEM.test(lines[i])) {
          list.appendChild(h("li", { text: lines[i].replace(LIST_ITEM, "") }));
          i++;
        }
        root.appendChild(list);
        continue;
      }
      var para = [];
      while (i < lines.length && lines[i].trim() && !LIST_ITEM.test(lines[i]) && !/^\s*```/.test(lines[i])) {
        para.push(lines[i].trim()); i++;
      }
      root.appendChild(h("p", { text: para.join(" ") }));
    }
    return root;
  }
  function firstCode(text) {
    var m = /```[^\n]*\n([\s\S]*?)\n\s*```/.exec(text || "");
    return m ? m[1] : "";
  }

  // ============================ decks ======================================
  var deckById = {};
  DECKS.forEach(function (d) {
    d.problems = d.problems || [];
    d.cards = d.cards || [];
    d.book = d.book || d.folder.split("/").slice(-2, -1)[0] || "book";
    d.bookTitle = d.bookTitle || d.book.replace(/[_-]+/g, " ").replace(/\b\w/g, function (c) { return c.toUpperCase(); });
    d.short = d.title.replace(/^(Chapter|Appendix)\s+(\w+)\s+[—-]\s+/, function (_, kind, n) { return (kind === "Chapter" ? "Ch " : "App ") + n + " · "; });
    deckById[d.id] = d;
  });
  var BOOKS = [];
  DECKS.forEach(function (d) {
    var b = BOOKS.filter(function (x) { return x.id === d.book; })[0];
    if (!b) { b = { id: d.book, title: d.bookTitle, decks: [] }; BOOKS.push(b); }
    b.decks.push(d);
  });

  // ============================ progress store =============================
  var KEY = "textbook-study/v2";
  function blank() {
    return { version: 2, updated: 0, cards: {}, problems: {}, log: [], tests: [], settings: { newPerDay: 15, mode: "recall", testSize: 20 } };
  }
  function normalize(s) {
    var b = blank();
    if (!s || typeof s !== "object") { return b; }
    b.updated = +s.updated || 0;
    b.cards = s.cards || {};
    b.problems = s.problems || {};
    b.log = Array.isArray(s.log) ? s.log : [];
    b.tests = Array.isArray(s.tests) ? s.tests : [];
    b.settings = Object.assign(b.settings, s.settings || {});
    return b;
  }
  // Progress from the first version of this page: "known" / "again" marks and saved code.
  function migrate() {
    var s = blank(), now = Date.now(), old, code;
    try { old = JSON.parse(localStorage.getItem("textbook-flashcards/v1")) || {}; } catch (e) { old = {}; }
    try { code = JSON.parse(localStorage.getItem("textbook-flashcards/code-v1")) || {}; } catch (e) { code = {}; }
    Object.keys(old).forEach(function (deckId) {
      Object.keys(old[deckId] || {}).forEach(function (key) {
        var mark = old[deckId][key], id = deckId + "/" + key;
        if (key[0] === "p") {
          s.problems[id] = Object.assign(s.problems[id] || {}, { status: mark === "known" ? "solved" : "retry" });
        } else if (mark === "known") {
          s.cards[id] = { reps: 1, ivl: 3, ease: 2.5, lapses: 0, due: dayStart(now) + DAY, last: now };
        } else if (mark === "again") {
          s.cards[id] = { reps: 1, ivl: 0, ease: 2.3, lapses: 1, due: now, last: now };
        }
      });
    });
    Object.keys(code).forEach(function (id) {
      var c = code[id] || {};
      s.problems[id] = Object.assign(s.problems[id] || {}, { code: c.code, hints: c.hints || 0 });
    });
    s.updated = Object.keys(s.cards).length || Object.keys(s.problems).length ? now : 0;
    return s;
  }
  var S;
  try {
    var raw = localStorage.getItem(KEY);
    S = raw ? normalize(JSON.parse(raw)) : migrate();
  } catch (e) { S = blank(); }

  var pushTimer = null;
  function save(quiet) {
    if (!quiet) { S.updated = Date.now(); }
    if (S.log.length > 30000) { S.log = S.log.slice(-30000); }
    try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* storage full or blocked */ }
    if (TOKEN && !quiet) {
      clearTimeout(pushTimer);
      pushTimer = setTimeout(pushState, 700);
    }
  }
  function pushState() {
    fetch("/state", {
      method: "POST", headers: { "Content-Type": "application/json", "X-Runner-Token": TOKEN },
      body: JSON.stringify(S), keepalive: true
    }).catch(function () { /* the next save retries */ });
  }
  function pullState() {
    if (!TOKEN) { return; }
    fetch("/state", { headers: { "X-Runner-Token": TOKEN } })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (remote) {
        if (remote && +remote.updated > S.updated) {
          S = normalize(remote);
          save(true);
          if (!session && !exam && !running) { route(); }
        } else if (S.updated) {
          pushState();
        }
      })
      .catch(function () { /* offline: keep local */ });
  }

  // ============================ scheduling =================================
  // A small SM-2 variant, the family Anki uses. Ratings: 1 again, 2 hard, 3 good, 4 easy.
  // ivl is in days; ivl 0 means "learning": seen, not yet remembered.
  function schedule(st, r, now) {
    st = st ? Object.assign({}, st) : { reps: 0, ivl: 0, ease: 2.5, lapses: 0 };
    if (r === 1) {
      if (st.ivl >= 1) { st.lapses++; }
      st.ivl = 0;
      st.ease = Math.max(1.3, st.ease - 0.2);
      st.due = now + 10 * 60000;
    } else {
      if (st.ivl < 1) {
        st.ivl = r === 4 ? 4 : 1;
        if (r === 2) { st.ease = Math.max(1.3, st.ease - 0.15); }
      } else if (r === 2) {
        st.ivl = Math.max(st.ivl + 1, st.ivl * 1.2);
        st.ease = Math.max(1.3, st.ease - 0.15);
      } else if (r === 3) {
        st.ivl = Math.max(st.ivl + 1, st.ivl * st.ease);
      } else {
        st.ivl = Math.max(st.ivl + 1, st.ivl * st.ease * 1.3);
        st.ease += 0.15;
      }
      st.ivl = Math.min(Math.round(st.ivl), 365);
      st.due = dayStart(now) + st.ivl * DAY;
    }
    st.reps++;
    st.last = now;
    return st;
  }
  function cardId(deck, card) { return deck.id + "/" + card.key; }
  function cardState(deck, card) { return S.cards[cardId(deck, card)]; }
  function cardKind(st, now) {
    if (!st) { return "new"; }
    if (st.ivl < 1) { return "learning"; }
    return st.ivl >= 21 ? "mature" : "young";
  }
  function isDue(st, now) { return !!st && st.due < dayStart(now) + DAY; }
  // New cards are rationed per day across all chapters, so "study everything" stays a sane size.
  function newLeftToday(now) {
    var today = dayKey(now), n = 0;
    for (var i = S.log.length - 1; i >= 0; i--) {
      var e = S.log[i];
      if (dayKey(e.t) !== today) { break; }
      if (e.n) { n++; }
    }
    return Math.max(0, S.settings.newPerDay - n);
  }
  function deckStats(deck, now) {
    var s = { total: deck.cards.length, due: 0, fresh: 0, learning: 0, young: 0, mature: 0, solved: 0, problems: deck.problems.length };
    deck.cards.forEach(function (c) {
      var st = cardState(deck, c), kind = cardKind(st, now);
      if (kind === "new") { s.fresh++; } else { s[kind]++; }
      if (isDue(st, now)) { s.due++; }
    });
    deck.problems.forEach(function (p) {
      var ps = S.problems[deck.id + "/" + p.key];
      if (ps && ps.status === "solved") { s.solved++; }
    });
    s.newToday = Math.min(s.fresh, newLeftToday(now));
    s.seen = s.total - s.fresh;
    return s;
  }
  function dayCounts() {
    var counts = {};
    S.log.forEach(function (e) { var k = dayKey(e.t); counts[k] = (counts[k] || 0) + 1; });
    return counts;
  }
  function streak(counts, now) {
    var n = 0, t = now;
    if (!counts[dayKey(t)]) { t -= DAY; }
    while (counts[dayKey(t)]) { n++; t -= DAY; }
    return n;
  }

  // ============================ chrome =====================================
  function setCrumbs(parts) {
    var nav = document.getElementById("crumbs");
    nav.textContent = "";
    parts.forEach(function (p, i) {
      if (i) { nav.appendChild(h("span", { class: "sep", text: "/" })); }
      nav.appendChild(p.href ? h("a", { href: p.href, text: p.text }) : h("span", { class: "cur", text: p.text }));
    });
    document.title = parts.length ? parts[parts.length - 1].text + " · Study" : "Study";
  }
  function currentTheme() {
    return document.documentElement.dataset.theme ||
      (window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  function setTheme(next) {
    if (next === "system") { delete document.documentElement.dataset.theme; }
    else { document.documentElement.dataset.theme = next; }
    try {
      if (next === "system") { localStorage.removeItem("textbook-flashcards/theme"); }
      else { localStorage.setItem("textbook-flashcards/theme", next); }
    } catch (e) { /* ignore */ }
    showThemeIcon();
  }
  function showThemeIcon() {
    document.getElementById("themeBtn").innerHTML = currentTheme() === "dark" ? ICON.sun : ICON.moon;
  }
  document.getElementById("themeBtn").addEventListener("click", function () {
    setTheme(currentTheme() === "dark" ? "light" : "dark");
  });
  showThemeIcon();

  function modal(title, body, onClose) {
    closeModal();
    var box = h("div", { class: "modal panel", role: "dialog", "aria-modal": "true", "aria-label": title },
      h("div", { class: "row", style: "margin-bottom:6px" }, h("h2", { text: title, style: "margin:0" }), h("span", { class: "spacer" }),
        h("button", { class: "iconbtn ghost", "aria-label": "Close", text: "✕", onclick: closeModal })),
      body);
    var scrim = h("div", { class: "scrim", onclick: function (e) { if (e.target === scrim) { closeModal(); } } }, box);
    scrim._onClose = onClose;
    document.body.appendChild(scrim);
    var focusable = box.querySelector("input, select, button:not(.iconbtn)") || box.querySelector("button");
    if (focusable) { focusable.focus(); }
  }
  function closeModal() {
    var scrim = document.querySelector(".scrim");
    if (!scrim) { return false; }
    scrim.remove();
    if (scrim._onClose) { scrim._onClose(); }
    return true;
  }

  // ============================ routing ====================================
  var session = null;   // the review in progress, if any
  var current = null;   // { onKey } of the view on screen

  function go(hash) { if (location.hash === hash) { route(); } else { location.hash = hash; } }
  function route() {
    stopRun();
    closeModal();
    var parts = location.hash.replace(/^#\/?/, "").split("/").map(function (s) { try { return decodeURIComponent(s); } catch (e) { return s; } });
    var name = parts[0] || "";
    current = null;
    view.textContent = "";
    if (name !== "study") { session = null; }
    if (name !== "test") { exam = null; }
    if (!DECKS.length) { return renderEmpty(); }
    if (name === "deck" && deckById[parts[1]]) { renderDeck(deckById[parts[1]], parts[2] === "code" ? "code" : "cards"); }
    else if (name === "study") { renderStudy(parts[1] || "all"); }
    else if (name === "test") { renderTest(parts[1]); }
    else if (name === "code" && deckById[parts[1]]) { renderCode(deckById[parts[1]], +parts[2] || 0); }
    else if (name === "search") { renderSearch(parts.slice(1).join("/")); }
    else { renderHome(); }
    if (name !== "search") { document.getElementById("search").value = ""; }
    window.scrollTo(0, 0);
  }
  window.addEventListener("hashchange", route);

  function renderEmpty() {
    setCrumbs([]);
    view.appendChild(h("div", { class: "panel empty narrow" },
      h("h2", { text: "No decks yet" }),
      h("p", { text: "Add a chapter folder with exercises.md, additional_exercises.md or coding_problems.md, then run:" }),
      h("pre", { class: "code", text: "python3 textbook/flashcards/build_cards.py" })));
  }

  // ============================ home =======================================
  function renderHome() {
    setCrumbs([]);
    var now = Date.now(), counts = dayCounts(), today = counts[dayKey(now)] || 0;
    var tot = { due: 0, fresh: 0, seen: 0, total: 0, solved: 0, problems: 0 };
    var stats = {};
    DECKS.forEach(function (d) {
      var s = stats[d.id] = deckStats(d, now);
      tot.due += s.due; tot.fresh += s.fresh; tot.seen += s.seen; tot.total += s.total;
      tot.solved += s.solved; tot.problems += s.problems;
    });
    tot.fresh = Math.min(tot.fresh, newLeftToday(now));
    var queue = tot.due + tot.fresh;

    var heroText = queue
      ? (tot.due ? plural(tot.due, "card") + " due" : "Nothing due") + (tot.fresh ? " and " + tot.fresh + " new to learn today." : ".")
      : (tot.seen ? "You're all caught up. Next reviews: " + nextDueText(now) + "." : "Start with any chapter below.");
    var resume = resumeProblem();
    view.appendChild(h("section", { class: "panel hero" },
      h("div", null, h("h1", { text: queue ? "Today's review" : "All caught up" }), h("p", { text: heroText })),
      h("div", { class: "cta" },
        resume ? h("button", { onclick: function () { go(resume.href); } }, icon("code"), "Continue: " + resume.label) : null,
        h("button", { onclick: function () { go("#/test"); } }, icon("check"), "Take a test", h("kbd", { text: "t" })),
        h("button", { class: "primary", disabled: !queue, onclick: function () { go("#/study/all"); } }, icon("cards"),
          queue ? "Study " + queue + " cards" : "No cards due", queue ? h("kbd", { text: "s" }) : null))));

    var mc = choiceScore(), tests = testAverage();
    view.appendChild(h("div", { class: "stats", style: "margin-top:14px" },
      stat("Reviewed today", today),
      stat("Day streak", streak(counts, now), streak(counts, now) === 1 ? "day" : "days"),
      stat("Cards learned", tot.seen, "/ " + tot.total),
      stat("Problems solved", tot.solved, "/ " + tot.problems),
      stat("Multiple-choice score", mc.total ? mc.pct : "—", mc.total ? "% of " + mc.total : null),
      stat("Test average", tests.n ? tests.pct : "—", tests.n ? "% over " + plural(tests.n, "test") : null)));

    view.appendChild(h("section", { class: "section" },
      h("div", { class: "section-head" }, h("h2", { text: "Activity" }), h("span", { class: "muted", text: "cards reviewed and problems solved per day, last 6 months" })),
      h("div", { class: "panel", style: "padding:16px 18px" }, heatmap(counts, now))));

    BOOKS.forEach(function (book) {
      var list = h("div", { class: "panel decks" },
        h("div", { class: "deck-row head" }, h("span", { text: "Chapter" }), h("span", { class: "c-bar", text: "Cards learned" }),
          h("span", { class: "c-code", text: "Coding" }), h("span", { class: "c-due", text: "Due" }), h("span")));
      book.decks.forEach(function (d) {
        var s = stats[d.id];
        list.appendChild(h("div", { class: "deck-row" },
          h("div", { style: "min-width:0" }, h("a", { class: "title", href: "#/deck/" + encodeURIComponent(d.id), text: d.title }),
            h("div", { class: "meta", text: plural(s.total, "card") + " · " + plural(s.problems, "coding problem") })),
          h("div", { class: "c-bar" }, progressBar(s), h("div", { class: "bar-label", text: s.seen + " / " + s.total })),
          h("div", { class: "c-code small muted num", text: s.problems ? s.solved + " / " + s.problems + " solved" : "—" }),
          h("div", { class: "c-due" }, h("span", { class: "due-pill " + (s.due + s.newToday ? "has" : "none"),
            text: s.due + s.newToday ? s.due + (s.newToday ? " + " + s.newToday + " new" : "") : "0" })),
          h("div", { class: "actions" },
            h("button", { class: s.due + s.newToday ? "primary" : "", disabled: !(s.due + s.newToday), title: "Review this chapter's cards",
              onclick: function () { go("#/study/" + encodeURIComponent(d.id)); } }, "Study"),
            d.problems.length ? h("button", { title: "Open the coding problems", onclick: function () { go("#/code/" + encodeURIComponent(d.id) + "/" + firstOpenProblem(d)); } }, "Code") : null)));
      });
      view.appendChild(h("section", { class: "book" },
        h("div", { class: "section-head" }, h("h2", { text: book.title }), h("span", { class: "muted", text: plural(book.decks.length, "chapter") })),
        list,
        h("div", { class: "legend" }, legendItem("var(--heat-4)", "mature (21+ days)"), legendItem("var(--heat-2)", "young"),
          legendItem("var(--hard)", "learning"), legendItem("var(--heat-0)", "new"))));
    });

    current = { onKey: function (k) {
      if (k === "s" && queue) { go("#/study/all"); return true; }
      if (k === "t") { go("#/test"); return true; }
    } };
  }
  function stat(label, value, unit, cls) {
    return h("div", { class: "stat" + (cls ? " " + cls : "") }, h("div", { class: "k", text: label }),
      h("div", { class: "v" }, String(value), unit ? h("small", { text: unit }) : null));
  }
  function legendItem(color, text) { return h("span", null, h("i", { style: "background:" + color }), text); }
  function progressBar(s) {
    var pct = function (n) { return s.total ? (n / s.total * 100) + "%" : "0"; };
    return h("div", { class: "bar", role: "img", "aria-label": s.mature + " mature, " + s.young + " young, " + s.learning + " learning, " + s.fresh + " new" },
      h("span", { class: "mature", style: "width:" + pct(s.mature) }), h("span", { class: "young", style: "width:" + pct(s.young) }),
      h("span", { class: "learning", style: "width:" + pct(s.learning) }));
  }
  function nextDueText(now) {
    var next = Infinity;
    Object.keys(S.cards).forEach(function (id) { next = Math.min(next, S.cards[id].due); });
    return next === Infinity ? "none scheduled" : fmtWhen(next);
  }
  function heatmap(counts, now) {
    var weeks = 26, end = new Date(now - ROLLOVER), grid = h("div", { class: "heat", role: "img" });
    var todayIdx = end.getDay();  // 0 = Sunday, rows run Sunday..Saturday
    var start = now - ((weeks - 1) * 7 + todayIdx) * DAY, total = 0, active = 0;
    for (var i = 0; i < weeks * 7; i++) {
      var t = start + i * DAY, k = dayKey(t), n = counts[k] || 0, cell = h("i");
      if (t > now) { cell.className = "future"; }
      else {
        cell.dataset.l = n ? (n < 10 ? 1 : n < 25 ? 2 : n < 50 ? 3 : 4) : 0;
        cell.title = k + ": " + (n ? plural(n, "review") : "no reviews");
        total += n; if (n) { active++; }
      }
      grid.appendChild(cell);
    }
    grid.setAttribute("aria-label", total + " reviews over " + active + " active days in the last 6 months");
    return h("div", null, grid, h("div", { class: "heat-legend" },
      h("span", { text: plural(total, "review") + " on " + plural(active, "day") + " ·", style: "margin-right:auto" }),
      "Less", [0, 1, 2, 3, 4].map(function (l) { return h("i", { style: "background:var(--heat-" + l + ")" }); }), "More"));
  }
  function firstOpenProblem(d) {
    for (var i = 0; i < d.problems.length; i++) {
      var ps = S.problems[d.id + "/" + d.problems[i].key];
      if (!ps || ps.status !== "solved") { return i + 1; }
    }
    return 1;
  }
  function resumeProblem() {
    var best = null;
    DECKS.forEach(function (d) {
      d.problems.forEach(function (p, i) {
        var ps = S.problems[d.id + "/" + p.key];
        if (ps && ps.edited && ps.status !== "solved" && (!best || ps.edited > best.t)) {
          best = { t: ps.edited, href: "#/code/" + encodeURIComponent(d.id) + "/" + (i + 1), label: d.short.split(" · ")[0] + " problem " + p.n };
        }
      });
    });
    return best;
  }

  // ============================ deck page ==================================
  function renderDeck(deck, tab) {
    var now = Date.now(), s = deckStats(deck, now), mc = choiceScore(deck.id), last = lastTest(deck.id);
    setCrumbs([{ text: deck.short }]);
    var queue = s.due + s.newToday;
    view.appendChild(h("div", { class: "page-head" },
      h("div", { style: "flex:1;min-width:260px" }, h("div", { class: "tag", text: deck.bookTitle }), h("h1", { text: deck.title }),
        h("div", { class: "sub", text: deck.pdf ? "Every card cites the pages of the book that answer it." : "" })),
      h("div", { class: "row" },
        deck.problems.length ? h("button", { onclick: function () { go("#/code/" + encodeURIComponent(deck.id) + "/" + firstOpenProblem(deck)); } }, icon("code"), "Practice coding") : null,
        testable(deck).length ? h("button", { onclick: function () { go("#/test/" + encodeURIComponent(deck.id)); } }, icon("check"), "Take a test", h("kbd", { text: "t" })) : null,
        h("button", { class: "primary", disabled: !queue, onclick: function () { go("#/study/" + encodeURIComponent(deck.id)); } }, icon("cards"),
          queue ? "Study " + queue + " cards" : "Nothing due", queue ? h("kbd", { text: "s" }) : null))));

    view.appendChild(h("div", { class: "stats" },
      stat("Due today", s.due, null, s.due ? "accent" : ""), stat("New today", s.newToday, "of " + s.fresh),
      stat("Cards learned", s.seen, "/ " + s.total), stat("Problems solved", s.solved, "/ " + s.problems),
      stat("Multiple-choice score", mc.total ? mc.pct : "—", mc.total ? "% of " + mc.total : null),
      stat("Last test", last ? Math.round(last[0] / last[1] * 100) : "—", last ? "% (" + last[0] + " / " + last[1] + ")" : null)));

    var body = h("div");
    var tabs = h("div", { class: "tabs", role: "tablist" });
    [["cards", "Flashcards", deck.cards.length], ["code", "Coding problems", deck.problems.length]].forEach(function (t) {
      if (!t[2]) { return; }
      tabs.appendChild(h("button", { role: "tab", "aria-selected": String(tab === t[0]),
        onclick: function () { history.replaceState(null, "", "#/deck/" + encodeURIComponent(deck.id) + (t[0] === "code" ? "/code" : "")); route(); } },
        t[1] + " ", h("span", { class: "count", text: t[2] })));
    });
    if (tab === "cards" && !deck.cards.length) { tab = "code"; }
    view.appendChild(h("section", { class: "section" }, tabs, body));
    if (tab === "code") { problemList(deck, body); } else { cardList(deck, body, now); }

    current = { onKey: function (k) {
      if (k === "s" && queue) { go("#/study/" + encodeURIComponent(deck.id)); return true; }
      if (k === "t" && testable(deck).length) { go("#/test/" + encodeURIComponent(deck.id)); return true; }
    } };
  }
  function cardLabel(card) { return (card.kind === "exercise" ? "Book exercise " : "Additional exercise ") + card.n; }
  var TYPE_NAME = { foundation: "Foundation", scenario: "Scenario" };
  function typePill(card) { return TYPE_NAME[card.type] ? h("span", { class: "pill type-" + card.type, text: TYPE_NAME[card.type] }) : null; }
  function statusPill(st, now) {
    var kind = cardKind(st, now);
    if (kind === "new") { return h("span", { class: "pill new", text: "New" }); }
    if (isDue(st, now)) { return h("span", { class: "pill due", text: "Due" }); }
    if (kind === "learning") { return h("span", { class: "pill learning", text: "Learning" }); }
    return h("span", { class: "pill review", title: "Interval " + fmtIvl(st.ivl), text: "Review " + fmtWhen(st.due) });
  }
  function cardList(deck, body, now) {
    var input = h("input", { type: "search", placeholder: "Filter these cards", "aria-label": "Filter cards" });
    var which = h("select", { "aria-label": "Show" },
      [["all", "All cards"], ["due", "Due"], ["new", "New"], ["learning", "Learning"], ["review", "Learned"],
        ["foundation", "Foundations"], ["scenario", "Scenarios"], ["figure", "With a figure"]].map(function (o) { return h("option", { value: o[0], text: o[1] }); }));
    var list = h("div", { class: "panel list" });
    body.appendChild(h("div", { class: "filters" }, input, which));
    body.appendChild(list);
    function draw() {
      var q = input.value.trim().toLowerCase(), f = which.value;
      list.textContent = "";
      deck.cards.forEach(function (card) {
        var st = cardState(deck, card), kind = cardKind(st, now);
        if (f === "due" && !isDue(st, now)) { return; }
        if (f === "new" && kind !== "new") { return; }
        if (f === "learning" && kind !== "learning") { return; }
        if (f === "review" && kind !== "young" && kind !== "mature") { return; }
        if ((f === "foundation" || f === "scenario") && card.type !== f) { return; }
        if (f === "figure" && !/(^|\n)Figure: /.test(card.a)) { return; }
        if (q && (card.q + " " + card.a).toLowerCase().indexOf(q) < 0) { return; }
        var bodyEl = null;
        var head = h("button", { class: "item-head", "aria-expanded": "false" },
          h("span", { class: "n", text: (card.kind === "exercise" ? "E" : "A") + card.n }),
          h("span", { class: "t" }, card.q, h("small", { text: (TYPE_NAME[card.type] ? TYPE_NAME[card.type] + " · " : "") + cardLabel(card) + (card.sections ? " · " + card.sections : "") })),
          statusPill(st, now));
        var item = h("div", { class: "item" }, head);
        head.addEventListener("click", function () {
          if (bodyEl) { bodyEl.remove(); bodyEl = null; head.setAttribute("aria-expanded", "false"); return; }
          bodyEl = h("div", { class: "item-body" }, rich(card.a),
            hasChoices(card) ? h("details", { class: "mc-peek" }, h("summary", { text: "Multiple-choice options" }),
              choiceList(card, { order: [0, 1, 2, 3], picked: null, reveal: true })) : null,
            citation(deck, card, "margin-top:12px"));
          item.appendChild(bodyEl);
          head.setAttribute("aria-expanded", "true");
        });
        list.appendChild(item);
      });
      if (!list.children.length) { list.appendChild(h("div", { class: "empty", text: "No cards match." })); }
    }
    input.addEventListener("input", draw);
    which.addEventListener("change", draw);
    draw();
  }
  function problemList(deck, body) {
    var list = h("div", { class: "panel list" });
    deck.problems.forEach(function (p, i) {
      var ps = S.problems[deck.id + "/" + p.key] || {};
      var pill = ps.status === "solved" ? h("span", { class: "pill solved", text: "Solved" })
        : ps.status === "retry" ? h("span", { class: "pill retry", text: "Redo" })
        : ps.code != null ? h("span", { class: "pill learning", text: "In progress" }) : h("span", { class: "pill", text: "Not started" });
      list.appendChild(h("div", { class: "item" }, h("button", { class: "item-head", onclick: function () { go("#/code/" + encodeURIComponent(deck.id) + "/" + (i + 1)); } },
        h("span", { class: "n", text: p.n }),
        h("span", { class: "t" }, p.title, h("small", { text: p.sourceLabel + (ps.hints ? " · " + plural(ps.hints, "hint") + " used" : "") })),
        pill)));
    });
    body.appendChild(list);
  }
  function citation(deck, card, style) {
    if (!card.pages) { return null; }
    var line = h("div", { class: "cite", style: style || null }, icon("book"));
    var text = h("div", null, h("b", { text: "Find it in the book: " }), "PDF " + (/[-,]/.test(card.pages) ? "pages " : "page "));
    card.pages.split(", ").forEach(function (range, i) {
      if (i) { text.appendChild(document.createTextNode(", ")); }
      var label = range.replace("-", "–");
      text.appendChild(deck.pdf
        ? h("a", { href: encodeURI(deck.pdf) + "#page=" + parseInt(range, 10), target: "_blank", rel: "noopener", text: label,
            onclick: function (e) { e.stopPropagation(); } })
        : document.createTextNode(label));
    });
    if (card.sections) { text.appendChild(document.createTextNode(" · " + card.sections)); }
    line.appendChild(text);
    return line;
  }

  // ============================ review session =============================
  function buildQueue(scope, now) {
    var decks = scope === "all" ? DECKS : [deckById[scope]].filter(Boolean);
    var due = [], fresh = [], allowed = newLeftToday(now);
    decks.forEach(function (d) {
      d.cards.forEach(function (c) {
        var st = cardState(d, c);
        if (!st) { if (allowed > 0) { fresh.push({ deck: d, card: c }); allowed--; } }
        else if (isDue(st, now)) { due.push({ deck: d, card: c, due: st.due }); }
      });
    });
    due.sort(function (a, b) { return a.due - b.due; });
    return due.concat(fresh);
  }
  function renderStudy(scope) {
    var deck = deckById[scope];
    if (scope !== "all" && !deck) { return go("#/"); }
    setCrumbs(scope === "all" ? [{ text: "Review all chapters" }] : [{ text: deck.short, href: "#/deck/" + encodeURIComponent(deck.id) }, { text: "Review" }]);
    if (!session || session.scope !== scope) {
      var q = buildQueue(scope, Date.now());
      session = { scope: scope, queue: q, total: q.length, done: 0, ratings: [0, 0, 0, 0, 0], start: Date.now(), history: [], revealed: false, ref: false,
        mode: S.settings.mode === "choice" ? "choice" : "recall", order: null, picked: null, mcRight: 0, mcTotal: 0 };
    }
    drawStudy();
  }
  function drawStudy() {
    var s = session, now = Date.now();
    view.textContent = "";
    var wrap = h("div", { class: "study" });
    view.appendChild(wrap);
    if (!s.queue.length) { return drawDone(wrap); }

    var item = s.queue[0], st = cardState(item.deck, item.card), kind = cardKind(st, now);
    var counts = { fresh: 0, learning: 0, review: 0 };
    s.queue.forEach(function (x) {
      var k = cardKind(cardState(x.deck, x.card), now);
      counts[k === "new" ? "fresh" : k === "learning" ? "learning" : "review"]++;
    });
    // Multiple choice: pick one of four, then see the full answer. Cards without options fall back to recall.
    var mc = s.mode === "choice" && hasChoices(item.card);
    if (mc && !s.order) { s.order = shuffled([0, 1, 2, 3]); }
    var answered = mc && s.picked != null, right = answered && s.order[s.picked] === item.card.correct;
    var shown = mc ? answered : s.revealed;
    var leave = function () { go(session.scope === "all" ? "#/" : "#/deck/" + encodeURIComponent(session.scope)); };

    wrap.appendChild(h("div", { class: "study-top" },
      h("span", { class: "counts" },
        h("span", { class: "c-new", title: "New" }, h("b", { text: counts.fresh }), " new"),
        h("span", { class: "c-learn", title: "Learning" }, h("b", { text: counts.learning }), " learning"),
        h("span", { class: "c-rev", title: "Review" }, h("b", { text: counts.review }), " review")),
      h("span", { class: "spacer" }),
      s.mcTotal ? h("span", { class: "score", title: "Multiple-choice answers this session", text: "Score " + s.mcRight + " / " + s.mcTotal }) : null,
      h("span", { text: s.done + " done · " + fmtDuration(now - s.start) }),
      modeToggle()));
    wrap.appendChild(h("div", { class: "progress" }, h("div", { style: "width:" + (s.done / Math.max(1, s.done + s.queue.length) * 100) + "%" })));

    var foot = mc ? (answered ? (right ? "Correct. Read the full answer, then continue." : "Not quite. Read the full answer; this card will come back in a few minutes.")
                              : "Pick the best answer. Say why the others are wrong.")
      : (s.revealed ? "How well did you know it?" : (s.mode === "choice" ? "This card has no multiple-choice options. " : "") + "Say the answer out loud first, then reveal it.");
    var card = h("article", { class: "panel flash", "aria-live": "polite" },
      h("div", { class: "row" },
        h("span", { class: "tag", text: (session.scope === "all" ? item.deck.short.split(" · ")[0] + " · " : "") + cardLabel(item.card) }),
        typePill(item.card), h("span", { class: "spacer" }), statusPill(st, now)),
      h("p", { class: "q", text: item.card.q }),
      mc ? choiceList(item.card, { order: s.order, picked: s.picked, reveal: answered, onPick: pick }) : null,
      shown ? h("div", { class: "answer" }, mc ? h("div", { class: "verdict " + (right ? "ok" : "no"), text: right ? "Correct" : "Incorrect" }) : null, rich(item.card.a)) : null,
      (shown || s.ref) ? citation(item.deck, item.card) : null,
      h("div", { class: "foot", text: foot }));
    if (!mc && !s.revealed) { card.style.cursor = "pointer"; card.addEventListener("click", function (e) { if (!e.target.closest("a, button")) { reveal(); } }); }
    wrap.appendChild(card);

    if (mc && answered) {
      wrap.appendChild(h("div", { class: "reveal" },
        right ? h("button", { title: "Counts as correct, but the card comes back sooner", onclick: function () { rate(2); } }, "I guessed", h("kbd", { text: "g" })) : null,
        h("button", { class: "primary", onclick: function () { rate(right ? 3 : 1); } }, "Continue", h("kbd", { text: "enter" }))));
    } else if (!mc && s.revealed) {
      var labels = ["", "Again", "Hard", "Good", "Easy"];
      wrap.appendChild(h("div", { class: "rate" }, [1, 2, 3, 4].map(function (r) {
        var next = schedule(st, r, now);
        return h("button", { class: "r" + r, onclick: function () { rate(r); } },
          h("span", null, labels[r], " ", h("kbd", { text: r })), h("small", { text: r === 1 ? "<10m" : fmtIvl(next.ivl) }));
      })));
    } else if (!mc) {
      wrap.appendChild(h("div", { class: "reveal" }, h("button", { class: "primary", onclick: reveal }, "Show answer", h("kbd", { text: "space" }))));
    }
    wrap.appendChild(h("div", { class: "study-sub" },
      item.card.pages && !shown ? h("button", { class: "ghost", "aria-pressed": String(s.ref), onclick: function () { s.ref = !s.ref; drawStudy(); } }, icon("book"), s.ref ? "Hide book reference" : "Where in the book?", h("kbd", { text: "b" })) : null,
      s.history.length ? h("button", { class: "ghost", onclick: undo }, "Undo", h("kbd", { text: "u" })) : null,
      h("button", { class: "ghost", onclick: leave }, "End session", h("kbd", { text: "esc" }))));

    current = { onKey: function (k) {
      if (k === "m") { setMode(s.mode === "choice" ? "recall" : "choice"); return true; }
      if (k === "b" && item.card.pages) { s.ref = !s.ref; drawStudy(); return true; }
      if (k === "u") { undo(); return true; }
      if (k === "Escape") { leave(); return true; }
      if (mc) {
        var at = choiceKey(k);
        if (!answered && at >= 0) { pick(at); return true; }
        if (answered && (k === " " || k === "Enter")) { rate(right ? 3 : 1); return true; }
        if (answered && right && k === "g") { rate(2); return true; }
        return;
      }
      if (k === " " || k === "Enter") { if (!s.revealed) { reveal(); } else { rate(3); } return true; }
      if (s.revealed && /^[1-4]$/.test(k)) { rate(+k); return true; }
    } };
  }
  function pick(at) { session.picked = at; drawStudy(); }
  function setMode(mode) {
    S.settings.mode = mode;
    save();
    if (session) { session.mode = mode; session.revealed = false; session.picked = null; session.order = null; drawStudy(); }
  }
  function modeToggle() {
    return h("div", { class: "seg", role: "group", "aria-label": "Study mode", title: "Switch mode (m)" },
      [["recall", "Recall"], ["choice", "Multiple choice"]].map(function (o) {
        return h("button", { "aria-pressed": String((session ? session.mode : S.settings.mode) === o[0]), onclick: function () { setMode(o[0]); } }, o[1]);
      }));
  }
  function reveal() { session.revealed = true; drawStudy(); }
  function rate(r) {
    var s = session, item = s.queue[0], now = Date.now(), id = cardId(item.deck, item.card);
    var before = S.cards[id];
    // c: a multiple-choice answer, 1 right / 0 wrong (absent for recall reviews).
    var mc = s.picked != null && s.order ? (s.order[s.picked] === item.card.correct ? 1 : 0) : undefined;
    S.cards[id] = schedule(before, r, now);
    S.log.push({ t: now, d: item.deck.id, k: item.card.key, r: r, n: before ? undefined : 1, c: mc });
    s.history.push({ item: item, before: before, logLen: S.log.length - 1, r: r, mc: mc });
    if (mc != null) { s.mcTotal++; s.mcRight += mc; }
    s.picked = null; s.order = null;
    s.queue.shift();
    if (r === 1) { s.queue.splice(Math.min(s.queue.length, 3), 0, item); }  // see it again soon
    else { s.done++; }
    s.ratings[r]++;
    s.revealed = false; s.ref = false;
    save();
    drawStudy();
  }
  function undo() {
    var s = session, last = s.history.pop();
    if (!last) { return; }
    var id = cardId(last.item.deck, last.item.card);
    if (last.before) { S.cards[id] = last.before; } else { delete S.cards[id]; }
    S.log.length = last.logLen;
    if (last.r === 1) {
      var at = s.queue.indexOf(last.item);
      if (at >= 0) { s.queue.splice(at, 1); }
    } else { s.done--; }
    s.ratings[last.r]--;
    if (last.mc != null) { s.mcTotal--; s.mcRight -= last.mc; }
    s.queue.unshift(last.item);
    s.picked = null; s.order = null;
    s.revealed = !(s.mode === "choice" && hasChoices(last.item.card)); s.ref = false;
    save();
    drawStudy();
  }
  function drawDone(wrap) {
    var s = session, reviewed = s.ratings.reduce(function (a, b) { return a + b; }, 0);
    var right = s.ratings[2] + s.ratings[3] + s.ratings[4];
    var back = s.scope === "all" ? "#/" : "#/deck/" + encodeURIComponent(s.scope);
    var more = buildQueue(s.scope, Date.now()).length;
    wrap.appendChild(h("div", { class: "panel done" },
      h("div", { class: "big", text: s.total ? "Done" : "Nothing to review" }),
      h("p", { class: "muted", text: s.total ? "Session complete. Next reviews: " + nextDueText(Date.now()) + "." : "No cards are due here right now, and today's new cards are used up." }),
      s.total ? h("div", { class: "stats" },
        stat("Cards", s.done), stat("Answers", reviewed),
        s.mcTotal ? stat("Multiple choice", s.mcRight, "/ " + s.mcTotal + " right")
          : stat("Recalled", reviewed ? Math.round(right / reviewed * 100) : 0, "%"),
        stat("Time", fmtDuration(Date.now() - s.start))) : null,
      h("div", { class: "row", style: "justify-content:center" },
        more ? h("button", { onclick: function () { session = null; route(); } }, "Keep going (" + more + " more)") : null,
        s.scope !== "all" && deckById[s.scope].problems.length ? h("button", { onclick: function () { go("#/code/" + encodeURIComponent(s.scope) + "/" + firstOpenProblem(deckById[s.scope])); } }, icon("code"), "Practice coding") : null,
        h("button", { class: "primary", onclick: function () { go(back); } }, s.scope === "all" ? "Back to overview" : "Back to chapter"))));
    current = { onKey: function (k) { if (k === "Enter" || k === "Escape") { go(back); return true; } } };
  }

  // ============================ multiple choice ============================
  function hasChoices(card) { return !!(card.choices && card.choices.length === 4 && card.correct != null); }
  function testable(deck) { return deck.cards.filter(hasChoices); }
  function shuffled(list) {
    var a = list.slice();
    for (var i = a.length - 1; i > 0; i--) { var j = Math.floor(Math.random() * (i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; }
    return a;
  }
  function choiceKey(k) {  // 1-4 or a-d -> position, else -1
    if (/^[1-4]$/.test(k)) { return +k - 1; }
    return k.length === 1 ? "abcd".indexOf(k.toLowerCase()) : -1;
  }
  // order: the card's option indexes in display order; picked: a display position or null;
  // reveal: mark the right option (and a wrong pick) instead of taking clicks.
  function choiceList(card, opts) {
    return h("div", { class: "choices", role: "group", "aria-label": "Answer choices" }, opts.order.map(function (idx, at) {
      var cls = "choice", mark = null;
      if (opts.reveal) {
        if (idx === card.correct) { cls += " right"; mark = at === opts.picked ? "Your answer · correct" : "Correct answer"; }
        else if (at === opts.picked) { cls += " wrong"; mark = "Your answer"; }
        else { cls += " dim"; }
      } else if (at === opts.picked) { cls += " picked"; }
      return h(opts.reveal ? "div" : "button", { class: cls, "aria-pressed": opts.reveal ? null : String(at === opts.picked),
        onclick: opts.reveal ? null : function (e) { e.stopPropagation(); opts.onPick(at); } },
        h("kbd", { text: "ABCD"[at] }), h("span", null, mark ? h("b", { class: "mark", text: mark }) : null, card.choices[idx]));
    }));
  }
  function choiceScore(deckId) {
    var right = 0, total = 0;
    S.log.forEach(function (e) { if (e.c != null && (!deckId || e.d === deckId)) { total++; right += e.c; } });
    return { right: right, total: total, pct: total ? Math.round(right / total * 100) : 0 };
  }

  // ============================ test mode ==================================
  // A scored run of multiple-choice questions over the chapters you pick. No feedback until
  // the end, and it doesn't touch the review schedule; results are kept in S.tests.
  var exam = null;   // the test in progress or just finished
  function lastTest(deckId) {
    for (var i = S.tests.length - 1; i >= 0; i--) {
      var by = S.tests[i].by || {};
      if (by[deckId] && by[deckId][1]) { return by[deckId]; }
    }
    return null;
  }
  function testAverage() {
    var right = 0, n = 0;
    S.tests.forEach(function (t) { right += t.right; n += t.n; });
    return { n: S.tests.length, pct: n ? Math.round(right / n * 100) : 0 };
  }
  function chapterTag(deck) { return deck.short.split(" · ")[0]; }
  function chapterNames(ids) {
    var names = ids.map(function (id) { return deckById[id] ? chapterTag(deckById[id]) : "?"; });
    return names.length > 4 ? names.slice(0, 3).join(", ") + " + " + (names.length - 3) + " more" : names.join(", ");
  }
  function renderTest(pre) {
    setCrumbs([{ text: "Test" }]);
    if (exam && exam.result) { return drawTestResult(); }
    if (exam) { return drawTestQuestion(); }
    drawTestSetup(pre);
  }
  function startTest(pairs) {
    exam = { items: pairs.map(function (x) { return { deck: x.deck, card: x.card, order: shuffled([0, 1, 2, 3]), pick: null }; }), i: 0, start: Date.now(), result: null };
    route();
  }
  function drawTestSetup(pre) {
    var decks = DECKS.filter(function (d) { return testable(d).length; });
    var wrap = h("div", { class: "narrow" });
    view.appendChild(wrap);
    if (!decks.length) {
      wrap.appendChild(h("div", { class: "panel empty" }, h("h2", { text: "No multiple-choice questions yet" }),
        h("p", { text: "Add a '### Choices' block to some cards, then run build_cards.py." })));
      return;
    }
    var chosen = {};
    if (pre && deckById[pre]) { chosen[pre] = true; }
    else if (S.tests.length) { S.tests[S.tests.length - 1].decks.forEach(function (id) { chosen[id] = true; }); }
    var size = h("select", { "aria-label": "Number of questions" }, [10, 20, 30, 50, 0].map(function (n) {
      return h("option", { value: n, text: n ? n + " questions" : "Every question", selected: (S.settings.testSize == null ? 20 : +S.settings.testSize) === n });
    }));
    var summary = h("span", { class: "muted small" });
    var startBtn = h("button", { class: "primary", onclick: start }, icon("check"), "Start test", h("kbd", { text: "enter" }));
    var boxes = [], lastAt = null;
    var list = h("div", { class: "panel list" });
    decks.forEach(function (d, at) {
      var box = h("input", { type: "checkbox" }), last = lastTest(d.id);
      box.checked = !!chosen[d.id];
      box.addEventListener("click", function (e) {
        if (e.shiftKey && lastAt != null) {  // shift-click picks the whole range, e.g. chapters 2-5
          for (var j = Math.min(at, lastAt); j <= Math.max(at, lastAt); j++) { boxes[j].checked = box.checked; }
        }
        lastAt = at;
        update();
      });
      boxes.push(box);
      list.appendChild(h("label", { class: "item pick-row" }, box, h("span", { class: "t", text: d.title }),
        h("span", { class: "small muted num", text: last ? "last " + Math.round(last[0] / last[1] * 100) + "%" : "" }),
        h("span", { class: "small muted num", text: plural(testable(d).length, "question") })));
    });
    function picked() { return decks.filter(function (d, at) { return boxes[at].checked; }); }
    function update() {
      var ds = picked(), pool = ds.reduce(function (n, d) { return n + testable(d).length; }, 0), want = +size.value;
      summary.textContent = pool ? (want ? Math.min(want, pool) : pool) + " of " + pool + " questions, from " + plural(ds.length, "chapter") + ", in random order"
        : "Pick at least one chapter.";
      startBtn.disabled = !pool;
    }
    function setAll(on) { boxes.forEach(function (b) { b.checked = on; }); update(); }
    function start() {
      var pairs = [];
      picked().forEach(function (d) { testable(d).forEach(function (c) { pairs.push({ deck: d, card: c }); }); });
      if (!pairs.length) { return; }
      pairs = shuffled(pairs);
      if (+size.value) { pairs = pairs.slice(0, +size.value); }
      S.settings.testSize = +size.value;
      save();
      startTest(pairs);
    }
    size.addEventListener("change", update);
    wrap.appendChild(h("div", { class: "page-head" }, h("div", { style: "flex:1" }, h("h1", { text: "Take a test" }),
      h("div", { class: "sub", text: "Multiple-choice questions from the chapters you pick, scored at the end. Tests don't change your review schedule." }))));
    wrap.appendChild(h("div", { class: "filters" }, h("button", { onclick: function () { setAll(true); } }, "All chapters"),
      h("button", { onclick: function () { setAll(false); } }, "None"), h("span", { class: "muted small", style: "align-self:center", text: "Shift-click to pick a range" }),
      h("span", { class: "spacer" }), size));
    wrap.appendChild(list);
    wrap.appendChild(h("div", { class: "row", style: "margin-top:14px" }, summary, h("span", { class: "spacer" }), startBtn));
    if (S.tests.length) {
      var past = h("div", { class: "panel list" });
      S.tests.slice(-8).reverse().forEach(function (t) {
        past.appendChild(h("div", { class: "item pick-row" },
          h("span", { class: "small muted num", text: dayKey(t.t) }), h("span", { class: "t", text: chapterNames(t.decks) }),
          h("span", { class: "small muted num", text: fmtDuration(t.dur || 0) }),
          h("b", { class: "num", text: t.right + " / " + t.n + " · " + Math.round(t.right / t.n * 100) + "%" })));
      });
      wrap.appendChild(h("section", { class: "section" }, h("div", { class: "section-head" }, h("h2", { text: "Past tests" }),
        h("span", { class: "muted", text: "average " + testAverage().pct + "% over " + plural(S.tests.length, "test") })), past));
    }
    update();
    current = { onKey: function (k, e) {
      if (k === "Enter" && !e.typing && !startBtn.disabled) { start(); return true; }
      if (k === "Escape") { go("#/"); return true; }
    } };
  }
  function drawTestQuestion() {
    var e = exam, it = e.items[e.i], n = e.items.length, last = e.i === n - 1;
    var answered = e.items.filter(function (x) { return x.pick != null; }).length;
    var wrap = h("div", { class: "study" });
    view.textContent = "";
    view.appendChild(wrap);
    function move(to) { e.i = Math.max(0, Math.min(n - 1, to)); drawTestQuestion(); }
    function next() { if (last) { finish(); } else { move(e.i + 1); } }
    function finish() {
      var open = n - answered;
      if (open && !confirm(plural(open, "question") + " unanswered; " + (open === 1 ? "it" : "they") + " will count as wrong. Finish the test?")) { return; }
      finishTest();
    }
    function quit() { if (!answered || confirm("End this test without a score?")) { exam = null; go("#/test"); } }
    wrap.appendChild(h("div", { class: "study-top" }, h("b", { text: "Question " + (e.i + 1) + " of " + n }), h("span", { class: "spacer" }),
      h("span", { text: answered + " answered · " + fmtDuration(Date.now() - e.start) })));
    wrap.appendChild(h("div", { class: "progress" }, h("div", { style: "width:" + (answered / n * 100) + "%" })));
    wrap.appendChild(h("article", { class: "panel flash" },
      h("p", { class: "q", text: it.card.q }),
      choiceList(it.card, { order: it.order, picked: it.pick, reveal: false, onPick: function (at) { it.pick = at; drawTestQuestion(); } }),
      h("div", { class: "foot", text: "No feedback until the end. You can go back and change an answer." })));
    wrap.appendChild(h("div", { class: "reveal" },
      h("button", { disabled: e.i === 0, onclick: function () { move(e.i - 1); } }, h("kbd", { text: "←" }), "Back"),
      h("button", { class: "primary", onclick: next }, last ? "Finish test" : "Next", h("kbd", { text: "enter" }))));
    wrap.appendChild(h("div", { class: "study-sub" },
      !last ? h("button", { class: "ghost", onclick: finish }, "Finish now") : null,
      h("button", { class: "ghost", onclick: quit }, "End test", h("kbd", { text: "esc" }))));
    current = { onKey: function (k) {
      var at = choiceKey(k);
      if (at >= 0) { it.pick = at; drawTestQuestion(); return true; }
      if (k === "Enter" || k === "ArrowRight" || k === " ") { next(); return true; }
      if (k === "ArrowLeft") { move(e.i - 1); return true; }
      if (k === "Escape") { quit(); return true; }
    } };
  }
  function finishTest() {
    var e = exam, by = {}, right = 0, missed = [], decks = [];
    e.items.forEach(function (it) {
      var ok = it.pick != null && it.order[it.pick] === it.card.correct;
      if (!by[it.deck.id]) { by[it.deck.id] = [0, 0]; decks.push(it.deck.id); }
      by[it.deck.id][1]++;
      if (ok) { by[it.deck.id][0]++; right++; } else { missed.push(cardId(it.deck, it.card)); }
    });
    decks.sort(function (a, b) { return DECKS.indexOf(deckById[a]) - DECKS.indexOf(deckById[b]); });
    e.result = { t: Date.now(), dur: Date.now() - e.start, decks: decks, n: e.items.length, right: right, by: by, missed: missed };
    S.tests.push(e.result);
    if (S.tests.length > 300) { S.tests = S.tests.slice(-300); }
    save();
    drawTestResult();
  }
  function drawTestResult() {
    var e = exam, r = e.result, pct = Math.round(r.right / r.n * 100);
    var wrong = e.items.filter(function (it) { return !(it.pick != null && it.order[it.pick] === it.card.correct); });
    var wrap = h("div", { class: "narrow" });
    view.textContent = "";
    view.appendChild(wrap);
    wrap.appendChild(h("div", { class: "panel done" },
      h("div", { class: "big", text: pct + "%" }),
      h("p", { class: "muted", text: r.right + " of " + r.n + " correct in " + fmtDuration(r.dur) + " · " + chapterNames(r.decks) }),
      r.decks.length > 1 ? h("div", { class: "by-chapter" }, r.decks.map(function (id) {
        var s = r.by[id];
        return h("div", { class: "by-row" }, h("span", { class: "t", text: deckById[id].short }),
          h("div", { class: "bar" }, h("span", { class: "mature", style: "width:" + (s[0] / s[1] * 100) + "%" })),
          h("span", { class: "num small", text: s[0] + " / " + s[1] }));
      })) : null,
      h("div", { class: "row", style: "justify-content:center;margin-top:20px" },
        wrong.length ? h("button", { onclick: function () { startTest(shuffled(wrong)); } }, "Retest the " + plural(wrong.length, "question") + " you missed") : null,
        h("button", { onclick: function () { exam = null; route(); } }, "New test"),
        h("button", { class: "primary", onclick: function () { go("#/"); } }, "Back to overview"))));

    var which = h("select", { "aria-label": "Show" }, [["missed", "Missed questions"], ["all", "All questions"]].map(function (o) {
      return h("option", { value: o[0], text: o[1], selected: o[0] === (wrong.length ? "missed" : "all") });
    }));
    var list = h("div", { class: "panel list" });
    function draw() {
      list.textContent = "";
      e.items.forEach(function (it, at) {
        var ok = wrong.indexOf(it) < 0;
        if (which.value === "missed" && ok) { return; }
        var bodyEl = null;
        var head = h("button", { class: "item-head", "aria-expanded": "false" },
          h("span", { class: "n", text: at + 1 }),
          h("span", { class: "t" }, it.card.q, h("small", { text: chapterTag(it.deck) + " · " + cardLabel(it.card) + (it.pick == null ? " · not answered" : "") })),
          h("span", { class: "pill " + (ok ? "solved" : "due"), text: ok ? "Correct" : "Missed" }));
        var item = h("div", { class: "item" }, head);
        function toggle() {
          if (bodyEl) { bodyEl.remove(); bodyEl = null; head.setAttribute("aria-expanded", "false"); return; }
          bodyEl = h("div", { class: "item-body" }, choiceList(it.card, { order: it.order, picked: it.pick, reveal: true }),
            h("div", { class: "answer", style: "margin-top:14px" }, rich(it.card.a)), citation(it.deck, it.card, "margin-top:12px"));
          item.appendChild(bodyEl);
          head.setAttribute("aria-expanded", "true");
        }
        head.addEventListener("click", toggle);
        list.appendChild(item);
        if (!ok && wrong.length <= 3) { toggle(); }
      });
      if (!list.children.length) { list.appendChild(h("div", { class: "empty", text: "Nothing missed." })); }
    }
    which.addEventListener("change", draw);
    wrap.appendChild(h("section", { class: "section" },
      h("div", { class: "section-head" }, h("h2", { text: "Review your answers" }), h("span", { class: "spacer" }), which), list));
    draw();
    current = { onKey: function (k) { if (k === "Escape") { go("#/"); return true; } } };
  }

  // ============================ coding workspace ===========================
  var MARK = "\x1e";
  var running = null;
  var SOLUTION_BY = { author: "The author's solution", ours: "Reference solution (ours, not the author's)" };

  function problemState(deck, p) {
    var id = deck.id + "/" + p.key;
    if (!S.problems[id]) { S.problems[id] = { hints: 0 }; }
    return S.problems[id];
  }
  function renderCode(deck, n) {
    if (!deck.problems.length) { return go("#/deck/" + encodeURIComponent(deck.id)); }
    var idx = Math.min(Math.max(n, 1), deck.problems.length) - 1;
    var p = deck.problems[idx], ps = problemState(deck, p);
    var showSolution = false;
    setCrumbs([{ text: deck.short, href: "#/deck/" + encodeURIComponent(deck.id) + "/code" }, { text: "Problem " + p.n }]);
    function goTo(i) { go("#/code/" + encodeURIComponent(deck.id) + "/" + (i + 1)); }

    // ---- left: problem, hints, solution
    var select = h("select", { "aria-label": "Problem", onchange: function () { goTo(+select.value); } }, deck.problems.map(function (x, i) {
      var xs = S.problems[deck.id + "/" + x.key] || {};
      return h("option", { value: i, selected: i === idx, text: (xs.status === "solved" ? "✓ " : xs.status === "retry" ? "↻ " : "") + x.n + ". " + x.title });
    }));
    var statusPillEl = h("span");
    var hintList = h("ol", { class: "hints" });
    var hintBtn = h("button", { onclick: nextHint });
    var solutionBox = h("div");
    var solutionBtn = h("button", { class: "ghost", onclick: toggleSolution });
    var left = h("section", { class: "panel ws-left" },
      h("div", { class: "ws-nav" },
        h("button", { class: "iconbtn", "aria-label": "Previous problem", title: "Previous problem (alt+←)", disabled: idx === 0, onclick: function () { goTo(idx - 1); }, text: "←" }),
        select,
        h("button", { class: "iconbtn", "aria-label": "Next problem", title: "Next problem (alt+→)", disabled: idx === deck.problems.length - 1, onclick: function () { goTo(idx + 1); }, text: "→" })),
      h("div", { class: "row" }, h("span", { class: "tag", text: "Problem " + p.n + " · " + p.sourceLabel }), h("span", { class: "spacer" }), statusPillEl),
      h("h1", { text: p.title }),
      rich(p.statement),
      h("div", { class: "block" }, h("div", { class: "block-head" }, h("h3", { text: "Hints" }), h("span", { class: "muted small", text: "step by step, in plain English" }), h("span", { class: "spacer" }), hintBtn), hintList),
      h("div", { class: "block" }, h("div", { class: "block-head" }, h("h3", { text: "Solution" }), h("span", { class: "spacer" }), solutionBtn), solutionBox),
      h("div", { class: "block row" },
        h("button", { class: "primary", onclick: function () { mark("solved"); } }, "Mark solved"),
        h("button", { onclick: function () { mark("retry"); } }, "Redo later"),
        h("span", { class: "spacer" }),
        h("button", { class: "ghost small", onclick: resetCode }, "Reset code")));

    // ---- right: editor, run, output
    var ed = createEditor(ps.code != null ? ps.code : p.starter, function (value) {
      ps.code = value; ps.edited = Date.now(); save();
    });
    var runBtn = h("button", { class: "primary", onclick: function () { runCode(ed.value(), "Output"); } }, icon("play"), "Run", h("kbd", { text: "ctrl+↵" }));
    var stopBtn = h("button", { class: "danger", hidden: true, onclick: stopRun }, icon("stop"), "Stop");
    var runState = h("span", { class: "runstate", "aria-live": "polite" });
    var outLabel = h("h3", { text: "Output" });
    var output = h("pre", { class: "output" });
    var figures = h("div", { class: "figures" });
    var outWrap = h("div", { class: "output-wrap", hidden: true }, h("div", { class: "block-head" }, outLabel, h("span", { class: "spacer" }), runState), output, figures);
    var right = h("section", { class: "ws-right" }, ed.node,
      h("div", { class: "editor-bar" }, runBtn, stopBtn, h("span", { class: "spacer" }),
        h("span", { class: "muted small", text: TOKEN ? "Runs locally with the repo's .venv" : "Open with serve.py to run code" })),
      outWrap);

    view.appendChild(h("div", { class: "ws" }, left, right));
    drawHints(false); drawSolution(); drawStatus();

    function drawStatus() {
      statusPillEl.replaceWith(statusPillEl = ps.status === "solved" ? h("span", { class: "pill solved", text: "Solved" })
        : ps.status === "retry" ? h("span", { class: "pill retry", text: "Redo later" }) : h("span"));
    }
    function drawHints(animate) {
      var shown = Math.min(ps.hints || 0, p.hints.length);
      hintList.textContent = "";
      p.hints.slice(0, shown).forEach(function (text, i) {
        hintList.appendChild(h("li", { class: animate && i === shown - 1 ? "new" : null, text: text }));
      });
      hintBtn.textContent = "";
      add(hintBtn, shown === 0 ? ["Show first hint ", h("kbd", { text: "h" })]
        : shown < p.hints.length ? ["Next hint (" + shown + "/" + p.hints.length + ") ", h("kbd", { text: "h" })]
        : "All " + p.hints.length + " hints shown");
      hintBtn.disabled = shown >= p.hints.length;
      if (!shown) { hintList.appendChild(h("p", { class: "muted small", style: "margin:0 0 0 -22px", text: plural(p.hints.length, "hint") + " available. Each one walks through the next line or two." })); }
    }
    function nextHint() {
      if ((ps.hints || 0) >= p.hints.length) { return; }
      ps.hints = (ps.hints || 0) + 1;
      save();
      drawHints(true);
    }
    function drawSolution() {
      solutionBox.textContent = "";
      solutionBtn.textContent = showSolution ? "Hide" : "Show solution";
      if (!showSolution) {
        solutionBox.appendChild(h("p", { class: "muted small", style: "margin:0", text: SOLUTION_BY[p.solutionBy] || "Reference solution" }));
        return;
      }
      solutionBox.appendChild(h("div", { class: "tag", style: "margin-bottom:8px", text: SOLUTION_BY[p.solutionBy] || "Solution" }));
      solutionBox.appendChild(rich(p.solution));
      var code = firstCode(p.solution);
      if (code) {
        solutionBox.appendChild(h("div", { class: "row" },
          h("button", { onclick: function () { runCode(code, "Output of the solution"); } }, icon("play"), "Run the solution"),
          h("button", { class: "ghost", onclick: function () {
            if (!confirm("Replace your code in the editor with the solution?")) { return; }
            ed.set(code); ps.code = code; save();
          } }, "Copy into editor")));
      }
    }
    function toggleSolution() {
      if (!showSolution && ps.status !== "solved" && (ps.hints || 0) < p.hints.length &&
          !confirm("Show the full solution? The hints walk you through it one step at a time, if you'd rather try those first.")) { return; }
      showSolution = !showSolution;
      drawSolution();
    }
    function mark(status) {
      var was = ps.status;
      ps.status = status;
      if (status === "solved" && was !== "solved") { S.log.push({ t: Date.now(), d: deck.id, k: p.key, p: 1 }); }
      save();
      drawStatus();
      select.options[idx].text = (status === "solved" ? "✓ " : "↻ ") + p.n + ". " + p.title;
      toast(status === "solved" ? "Marked solved" : "Marked to redo later");
      if (status === "solved" && idx < deck.problems.length - 1) { setTimeout(function () { goTo(idx + 1); }, 450); }
    }
    function resetCode() {
      if (!confirm("Throw away your code for this problem and start from the starter code? Hints are hidden again too.")) { return; }
      delete ps.code; delete ps.edited; ps.hints = 0;
      save();
      ed.set(p.starter);
      drawHints(false);
    }

    // ---- running
    function showOutput(text, label) {
      var plain = [], figs = [], exit = null;
      text.split("\n").forEach(function (line) {
        if (line.indexOf(MARK + "FIG:") === 0) { figs.push(line.slice(5)); }
        else if (line.indexOf(MARK + "EXIT:") === 0) { exit = line.slice(6).split(":"); }
        else { plain.push(line); }
      });
      var out = plain.join("\n").replace(/\n+$/, "").replace(/[^\n]*\r(?!\n)/g, "");
      if (out.length > 200000) { out = "[... earlier output trimmed ...]\n" + out.slice(-200000); }
      var stick = output.scrollTop + output.clientHeight >= output.scrollHeight - 30;
      output.textContent = out || (exit ? "(no output)" : "");
      if (stick) { output.scrollTop = output.scrollHeight; }
      while (figures.children.length < figs.length) {
        figures.appendChild(h("img", { alt: "Figure " + (figures.children.length + 1), src: "data:image/png;base64," + figs[figures.children.length] }));
      }
      outLabel.textContent = label;
      if (exit) {
        var code = +exit[0];
        runState.textContent = code === 0 ? "Finished in " + exit[1] + "s" : code < 0 ? "Stopped" : "Error (exit " + code + ") after " + exit[1] + "s";
        runState.className = "runstate " + (code === 0 ? "ok" : "bad");
      } else { runState.textContent = "Running…"; runState.className = "runstate"; }
    }
    function runCode(code, label) {
      outWrap.hidden = false;
      figures.textContent = "";
      if (!TOKEN) {
        outLabel.textContent = "Output";
        runState.textContent = "";
        output.textContent = "This page was opened as a file, which can't run code.\n\nFrom the repo root, run:\n\n    python3 textbook/flashcards/serve.py\n\nand use the tab it opens (http://localhost:8765/). With the server, your progress also syncs to a file, so it follows you between the two.";
        return;
      }
      if (running) { return; }
      var run = { id: Date.now().toString(36) + Math.random().toString(16).slice(2), abort: new AbortController(), btns: [runBtn, stopBtn] };
      running = run;
      runBtn.hidden = true; stopBtn.hidden = false;
      showOutput("", label);
      var text = "", decoder = new TextDecoder();
      function finish(note) {
        if (running !== run) { return; }
        running = null;
        runBtn.hidden = false; stopBtn.hidden = true;
        if (text.indexOf(MARK + "EXIT:") < 0) { runState.textContent = note || "Stopped"; runState.className = "runstate bad"; }
      }
      fetch("/run", {
        method: "POST", headers: { "Content-Type": "application/json", "X-Runner-Token": TOKEN },
        body: JSON.stringify({ code: code, folder: deck.folder, id: run.id }), signal: run.abort.signal
      }).then(function (res) {
        if (!res.ok) { return res.text().then(function (t) { text = t; showOutput(t, label); finish("Couldn't run"); }); }
        var reader = res.body.getReader();
        function pump() {
          return reader.read().then(function (chunk) {
            if (chunk.done) { text += decoder.decode(); showOutput(text, label); finish(); return; }
            text += decoder.decode(chunk.value, { stream: true });
            if (running === run) { showOutput(text, label); }
            return pump();
          });
        }
        return pump();
      }).catch(function () { finish(run.abort.signal.aborted ? "Stopped" : "Lost the runner. Is serve.py still running?"); });
      outWrap.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }

    current = {
      editor: ed,
      onKey: function (k, e) {
        if ((e.ctrlKey || e.metaKey) && k === "Enter") { runCode(ed.value(), "Output"); return true; }
        if (e.altKey && k === "ArrowLeft" && idx > 0) { goTo(idx - 1); return true; }
        if (e.altKey && k === "ArrowRight" && idx < deck.problems.length - 1) { goTo(idx + 1); return true; }
        if (e.ctrlKey || e.metaKey || e.altKey || e.typing) { return; }
        if (k === "h") { nextHint(); return true; }
        if (k === "e") { ed.focus(); return true; }
        if (k === "j") { if (idx < deck.problems.length - 1) { goTo(idx + 1); } return true; }
        if (k === "k") { if (idx > 0) { goTo(idx - 1); } return true; }
      }
    };
  }
  function stopRun() {
    if (!running) { return; }
    var run = running;
    running = null;
    fetch("/stop", { method: "POST", headers: { "Content-Type": "application/json", "X-Runner-Token": TOKEN }, body: JSON.stringify({ id: run.id }) })
      .catch(function () { /* ignore */ }).then(function () { run.abort.abort(); });
    run.btns[0].hidden = false; run.btns[1].hidden = true;
  }

  // ---- the editor: a textarea over a highlighted copy of its text
  function createEditor(initial, onChange) {
    var ta = h("textarea", { spellcheck: "false", autocapitalize: "off", autocomplete: "off", autocorrect: "off", "aria-label": "Your code", wrap: "off" });
    var pre = h("pre", { class: "hl", "aria-hidden": "true" });
    var gutter = h("div", { class: "gutter", "aria-hidden": "true" });
    var node = h("div", { class: "editor" }, gutter, h("div", { class: "area" }, pre, ta));
    var lines = 0;
    ta.value = initial || "";
    function paint() {
      pre.innerHTML = highlight(ta.value) + "\n ";
      var n = ta.value.split("\n").length;
      if (n !== lines) {
        lines = n;
        var nums = [];
        for (var i = 1; i <= n; i++) { nums.push(i); }
        gutter.textContent = nums.join("\n");
      }
      sync();
    }
    function sync() { pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft; gutter.scrollTop = ta.scrollTop; }
    function changed() { paint(); onChange(ta.value); }
    function insert(text) {
      if (!document.execCommand || !document.execCommand("insertText", false, text)) {
        ta.setRangeText(text, ta.selectionStart, ta.selectionEnd, "end");
        changed();
      }
    }
    function lineRange() {
      var v = ta.value, start = v.lastIndexOf("\n", ta.selectionStart - 1) + 1;
      var endAt = ta.selectionEnd > ta.selectionStart && v[ta.selectionEnd - 1] === "\n" ? ta.selectionEnd - 1 : ta.selectionEnd;
      var end = v.indexOf("\n", endAt);
      return [start, end < 0 ? v.length : end];
    }
    function replaceLines(fn) {
      var r = lineRange(), block = ta.value.slice(r[0], r[1]), next = fn(block.split("\n")).join("\n");
      ta.setSelectionRange(r[0], r[1]);
      insert(next);
      ta.setSelectionRange(r[0], r[0] + next.length);
    }
    ta.addEventListener("input", changed);
    ta.addEventListener("scroll", sync);
    ta.addEventListener("keydown", function (e) {
      var start = ta.selectionStart, end = ta.selectionEnd, v = ta.value, lineStart = v.lastIndexOf("\n", start - 1) + 1;
      if ((e.ctrlKey || e.metaKey) && e.key === "/") {
        e.preventDefault();
        replaceLines(function (ls) {
          var on = ls.every(function (l) { return !l.trim() || /^\s*#/.test(l); });
          var ind = Math.min.apply(null, ls.filter(function (l) { return l.trim(); }).map(function (l) { return /^ */.exec(l)[0].length; }).concat([1e9]));
          return ls.map(function (l) {
            if (!l.trim()) { return l; }
            return on ? l.replace(/^(\s*)# ?/, "$1") : l.slice(0, ind) + "# " + l.slice(ind);
          });
        });
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) { return; }
      if (e.key === "Tab") {
        e.preventDefault();
        if (start === end && !e.shiftKey) { insert("    ".slice((start - lineStart) % 4)); return; }
        replaceLines(function (ls) { return ls.map(function (l) { return e.shiftKey ? l.replace(/^ {1,4}/, "") : (l ? "    " + l : l); }); });
      } else if (e.key === "Enter") {
        e.preventDefault();
        var line = v.slice(lineStart, start), indent = /^ */.exec(line)[0];
        if (/:\s*(#.*)?$/.test(line)) { indent += "    "; }
        else if (/^\s*(return|pass|break|continue|raise)\b/.test(line)) { indent = indent.slice(4); }
        insert("\n" + indent);
      } else if (e.key === "Backspace" && start === end) {
        var before = v.slice(lineStart, start);
        if (before && /^ +$/.test(before)) {
          e.preventDefault();
          ta.setSelectionRange(start - ((before.length - 1) % 4 + 1), start);
          insert("");
        }
      } else if (e.key === "Escape") { ta.blur(); }
    });
    paint();
    return {
      node: node,
      value: function () { return ta.value; },
      set: function (v) { ta.value = v || ""; paint(); },
      focus: function () { ta.focus(); }
    };
  }

  // ============================ search =====================================
  var searchBox = document.getElementById("search"), searchTimer;
  searchBox.addEventListener("input", function () {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(function () {
      var q = searchBox.value.trim();
      var target = q ? "#/search/" + encodeURIComponent(q) : "#/";
      if (location.hash.indexOf("#/search/") === 0) { history.replaceState(null, "", target); route(); searchBox.focus(); }
      else if (q) { location.hash = target; }
    }, 180);
  });
  searchBox.addEventListener("keydown", function (e) {
    if (e.key === "Escape") { searchBox.value = ""; searchBox.blur(); if (location.hash.indexOf("#/search/") === 0) { go("#/"); } }
    if (e.key === "Enter") { var first = view.querySelector(".result"); if (first) { first.click(); } }
  });
  function renderSearch(q) {
    setCrumbs([{ text: "Search" }]);
    searchBox.value = q;
    var terms = q.toLowerCase().split(/\s+/).filter(Boolean), results = [];
    function matches(text) { var t = text.toLowerCase(); return terms.every(function (w) { return t.indexOf(w) >= 0; }); }
    DECKS.forEach(function (d) {
      d.cards.forEach(function (c) {
        if (terms.length && matches(c.q + " " + c.a + " " + (c.sections || ""))) {
          results.push({ deck: d, title: c.q, where: d.short + " · " + cardLabel(c), body: c.a, href: "#/deck/" + encodeURIComponent(d.id), card: c });
        }
      });
      d.problems.forEach(function (p, i) {
        if (terms.length && matches(p.title + " " + p.statement)) {
          results.push({ deck: d, title: p.title, where: d.short + " · Coding problem " + p.n, body: p.statement, href: "#/code/" + encodeURIComponent(d.id) + "/" + (i + 1) });
        }
      });
    });
    var list = h("div", { class: "panel list" });
    results.slice(0, 200).forEach(function (r) {
      var a = h("a", { class: "result", href: r.href },
        h("div", { class: "where", text: r.where }), h("div", { html: mark(r.title) }), h("div", { class: "snip", html: mark(snippet(r.body)) }));
      if (r.card) {
        a.addEventListener("click", function (e) {
          e.preventDefault();
          modal(r.where, h("div", null, h("p", { style: "font-weight:600;font-size:17px;margin:0 0 14px", text: r.card.q }), rich(r.card.a), citation(r.deck, r.card, "margin-top:14px")));
        });
      }
      list.appendChild(a);
    });
    if (!results.length) { list.appendChild(h("div", { class: "empty", text: terms.length ? "Nothing matches “" + q + "”." : "Type to search every card and problem." })); }
    view.appendChild(h("div", { class: "page-head" }, h("div", null, h("h1", { text: "Search" }),
      h("div", { class: "sub", text: plural(results.length, "result") + (results.length > 200 ? ", showing the first 200" : "") }))));
    view.appendChild(list);
    function snippet(text) {
      var t = String(text).replace(/```[\s\S]*?```/g, " ").replace(/\s+/g, " "), at = t.toLowerCase().indexOf(terms[0] || "");
      var from = Math.max(0, at - 60);
      return (from ? "…" : "") + t.slice(from, from + 220) + (t.length > from + 220 ? "…" : "");
    }
    function mark(text) {
      var out = esc(text);
      terms.forEach(function (w) {
        out = out.replace(new RegExp("(" + esc(w).replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")(?![^<]*>)", "gi"), "<mark>$1</mark>");
      });
      return out;
    }
  }

  // ============================ settings + help ============================
  function openSettings() {
    var perDay = h("input", { type: "number", min: 0, max: 200, value: S.settings.newPerDay, style: "width:90px",
      onchange: function () { S.settings.newPerDay = Math.max(0, Math.min(200, Math.round(+perDay.value || 0))); perDay.value = S.settings.newPerDay; save(); } });
    var theme = h("select", { onchange: function () { setTheme(theme.value); } },
      [["system", "Match system"], ["light", "Light"], ["dark", "Dark"]].map(function (o) {
        return h("option", { value: o[0], text: o[1], selected: (document.documentElement.dataset.theme || "system") === o[0] });
      }));
    var modeSel = h("select", { onchange: function () { setMode(modeSel.value); } },
      [["recall", "Recall"], ["choice", "Multiple choice"]].map(function (o) {
        return h("option", { value: o[0], text: o[1], selected: (S.settings.mode || "recall") === o[0] });
      }));
    var file = h("input", { type: "file", accept: "application/json,.json", hidden: true, onchange: importFile });
    modal("Settings", h("div", null,
      h("div", { class: "field" }, h("b", { text: "New cards per day" }), perDay, h("p", { text: "Across all chapters, taken in reading order. Reviews of cards you've already seen are never capped." })),
      h("div", { class: "field" }, h("b", { text: "Review mode" }), modeSel,
        h("p", { text: "Recall: say the answer, reveal it, rate yourself. Multiple choice: pick one of four and keep a score. Switch any time during a review with m." })),
      h("div", { class: "field" }, h("b", { text: "Theme" }), theme),
      h("div", { class: "field" }, h("b", { text: "Back up progress" }), h("button", { onclick: exportFile }, "Export"),
        h("p", { text: TOKEN ? "Progress is saved in this browser and synced to textbook/flashcards/progress.json." : "Progress is saved in this browser only. Open the page with serve.py to also keep it in a file." })),
      h("div", { class: "field" }, h("b", { text: "Restore progress" }), h("button", { onclick: function () { file.click(); } }, "Import"), file,
        h("p", { text: "Replaces your current progress with an exported file." })),
      h("div", { class: "field" }, h("b", { text: "Reset everything" }), h("button", { class: "danger", onclick: resetAll }, "Reset"),
        h("p", { text: "Forgets every review, solved problem and saved piece of code." }))), function () { if (!session) { route(); } });
  }
  function exportFile() {
    var blob = new Blob([JSON.stringify(S, null, 1)], { type: "application/json" });
    var a = h("a", { href: URL.createObjectURL(blob), download: "study-progress-" + dayKey(Date.now()) + ".json" });
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
  }
  function importFile(e) {
    var f = e.target.files[0];
    if (!f) { return; }
    f.text().then(function (text) {
      var data = JSON.parse(text);
      if (!data || data.version !== 2 || typeof data.cards !== "object") { throw new Error("not a progress file"); }
      if (!confirm("Replace your current progress with this file?")) { return; }
      S = normalize(data);
      save();
      closeModal();
      toast("Progress restored");
    }).catch(function () { toast("That file isn't a progress export."); });
  }
  function resetAll() {
    if (!confirm("Forget all your reviews, test scores, solved problems and saved code? Export first if you might want them back.")) { return; }
    var settings = S.settings;
    S = blank();
    S.settings = settings;
    save();
    closeModal();
    toast("Progress reset");
  }
  function openHelp() {
    var rows = [
      ["Anywhere"], ["/", "Search"], ["?", "This list"], ["esc", "Close, or leave the current screen"],
      ["Overview and chapter pages"], ["s", "Start reviewing"], ["t", "Take a test"],
      ["Reviewing cards"], ["m", "Switch between recall and multiple choice"], ["space", "Show the answer, then rate it Good"], ["1 2 3 4", "Again, Hard, Good, Easy"],
      ["b", "Where in the book"], ["u", "Undo the last rating"],
      ["Multiple choice and tests"], ["1 2 3 4  or  a b c d", "Pick an answer"], ["enter", "Continue / next question"], ["g", "Right, but I guessed (review it sooner)"], ["←", "Previous question (tests)"],
      ["Coding problems"], ["ctrl + enter", "Run your code"], ["h", "Next hint"], ["e", "Jump into the editor"], ["esc", "Leave the editor"],
      ["j  k  or  alt + ← →", "Next / previous problem"], ["tab  shift + tab", "Indent / dedent (in the editor)"], ["ctrl + /", "Comment / uncomment lines"]
    ];
    modal("Keyboard shortcuts", h("table", { class: "keys-table" }, rows.map(function (r) {
      return r.length === 1 ? h("tr", { class: "h" }, h("td", { colspan: 2, text: r[0] }))
        : h("tr", null, h("td", null, r[0].split("  ").map(function (k) { return [h("kbd", { text: k }), " "]; })), h("td", { text: r[1] }));
    })));
  }
  document.getElementById("settingsBtn").addEventListener("click", openSettings);
  document.getElementById("helpBtn").addEventListener("click", openHelp);

  // ============================ keyboard ===================================
  document.addEventListener("keydown", function (e) {
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable;
    if (e.key === "Escape" && closeModal()) { e.preventDefault(); return; }
    if (document.querySelector(".scrim")) { return; }
    if (!typing && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (e.key === "/") { e.preventDefault(); searchBox.focus(); searchBox.select(); return; }
      if (e.key === "?") { e.preventDefault(); openHelp(); return; }
    }
    if (!current || !current.onKey) { return; }
    if (typing && !(e.ctrlKey || e.metaKey || e.altKey)) { return; }
    e.typing = typing;
    if (current.onKey(e.key, e)) { e.preventDefault(); }
  });

  // Keep the overview's numbers fresh when you come back to the tab.
  document.addEventListener("visibilitychange", function () {
    if (!document.hidden && !session && !exam && !running && /^#?\/?$|^#\/deck\//.test(location.hash)) { pullState(); }
  });

  route();
  pullState();
})();
