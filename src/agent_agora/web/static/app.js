const POLL_MS = 2000;

const state = {
  runs: [],
  selectedId: null,
  selectedRun: null,
  statusFilter: "all",
  query: "",
  topic: null,
  pollTimer: null,
};

const elements = {
  runList: document.querySelector("#run-list"),
  search: document.querySelector("#run-search"),
  refresh: document.querySelector("#refresh-button"),
  empty: document.querySelector("#empty-state"),
  view: document.querySelector("#run-view"),
  meta: document.querySelector("#run-meta"),
  badge: document.querySelector("#status-badge"),
  time: document.querySelector("#archive-time"),
  summary: document.querySelector("#summary-grid"),
  tabs: document.querySelector("#topic-tabs"),
  context: document.querySelector("#topic-context"),
  threads: document.querySelector("#thread-list"),
  stance: document.querySelector("#show-stance"),
  runProgress: document.querySelector("#run-progress"),
};

function progressParts(progress) {
  if (!progress) return null;
  const done = progress.completed_writes ?? progress.completed_rounds;
  const total = progress.total_writes ?? progress.total_rounds;
  if (!Number.isFinite(done) || !Number.isFinite(total) || total <= 0) return null;
  return {
    done,
    total,
    phase: String(progress.phase ?? "").trim(),
    percent: Math.min(100, Math.max(0, (done / total) * 100)),
  };
}

function progressBarElement(parts, { compact = false, running = false } = {}) {
  const wrap = document.createElement("div");
  wrap.className = `progress${compact ? " compact" : ""}${running ? " running" : ""}`;
  const track = document.createElement("div");
  track.className = "progress-track";
  track.setAttribute("role", "progressbar");
  track.setAttribute("aria-valuemin", "0");
  track.setAttribute("aria-valuemax", String(parts.total));
  track.setAttribute("aria-valuenow", String(parts.done));
  track.setAttribute(
    "aria-label",
    compact ? `${parts.done} of ${parts.total} writes` : "Simulation progress"
  );
  const fill = document.createElement("div");
  fill.className = "progress-fill";
  fill.style.width = `${parts.percent}%`;
  track.append(fill);
  wrap.append(track);
  if (!compact) {
    const label = document.createElement("p");
    label.className = "progress-label";
    const phase = parts.phase ? ` · ${parts.phase}` : "";
    label.textContent = `${parts.done}/${parts.total} writes (${Math.round(parts.percent)}%)${phase}`;
    wrap.append(label);
  }
  return wrap;
}

async function loadRuns({ silent = false } = {}) {
  if (!silent) elements.runList.textContent = "Loading archives…";
  try {
    const response = await fetch("/api/runs", { cache: "no-store" });
    if (!response.ok) throw new Error(`Archive request failed (${response.status})`);
    state.runs = (await response.json()).runs;
    followSelectedRun();
    renderRunList();
    const selected = state.runs.find((run) => run.id === state.selectedId);
    const unchanged =
      selected &&
      state.selectedRun &&
      selected.status !== "running" &&
      state.selectedRun.status !== "running" &&
      selected.status === state.selectedRun.status &&
      selected.archived_at === (state.selectedRun.archive?.archived_at ?? null);
    if (state.selectedId && !unchanged) await refreshSelectedRun();
  } catch (error) {
    if (silent) return;
    elements.runList.textContent = "";
    const message = document.createElement("p");
    message.className = "error";
    message.textContent = error.message;
    elements.runList.append(message);
  }
}

function followSelectedRun() {
  if (!state.selectedId) return;
  if (state.runs.some((run) => run.id === state.selectedId)) return;
  const previous = state.selectedRun?.experiment;
  if (!previous) {
    state.selectedId = null;
    return;
  }
  const match = state.runs.find(
    (run) => run.experiment_name === previous.name && run.seed === previous.seed
  );
  state.selectedId = match ? match.id : null;
}

function renderRunList() {
  elements.runList.textContent = "";
  const query = state.query.toLowerCase();
  const visible = state.runs.filter((run) => {
    const statusMatches = state.statusFilter === "all" || run.status === state.statusFilter;
    const haystack = `${run.experiment_name} ${run.seed} ${run.archive_name}`.toLowerCase();
    return statusMatches && haystack.includes(query);
  });
  if (!visible.length) {
    const empty = document.createElement("p");
    empty.className = "run-item-meta";
    empty.textContent = "No matching archives.";
    elements.runList.append(empty);
    return;
  }
  visible.forEach((run) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `run-item${run.id === state.selectedId ? " selected" : ""}`;
    button.addEventListener("click", () => selectRun(run));

    const title = document.createElement("span");
    title.className = "run-item-title";
    title.textContent = run.experiment_name;
    const meta = document.createElement("span");
    meta.className = "run-item-meta";
    const dot = document.createElement("span");
    dot.className = `mini-status ${run.status}`;
    const progress = run.progress;
    const done = progress?.completed_writes ?? progress?.completed_rounds;
    const total = progress?.total_writes ?? progress?.total_rounds;
    const turns =
      Number.isFinite(done) && Number.isFinite(total)
        ? ` · ${done}/${total} writes`
        : ` · ${run.thread_count} threads`;
    meta.append(dot, `${run.status} · seed ${run.seed}${turns}`);
    button.append(title, meta);
    const parts = progressParts(progress);
    if (parts && (run.status === "running" || run.status === "paused" || parts.done < parts.total)) {
      button.append(progressBarElement(parts, { compact: true, running: run.status === "running" }));
    }
    elements.runList.append(button);
  });
}

async function selectRun(run, { keepTopic = false } = {}) {
  state.selectedId = run.id;
  renderRunList();
  elements.empty.classList.add("hidden");
  elements.view.classList.remove("hidden");
  if (!keepTopic) {
    elements.threads.textContent = "";
  }
  const response = await fetch(
    `/api/runs/${encodeURIComponent(run.status)}/${encodeURIComponent(run.archive_name)}`,
    { cache: "no-store" }
  );
  if (!response.ok) {
    elements.meta.textContent = "Could not load archive";
    return;
  }
  state.selectedRun = await response.json();
  const topics = normalizedTopics(state.selectedRun);
  if (!keepTopic) {
    state.topic = null;
  } else if (state.topic != null && !topics.some((topic) => topic.slug === state.topic)) {
    state.topic = null;
  }
  renderSelectedRun();
}

async function refreshSelectedRun() {
  const run = state.runs.find((item) => item.id === state.selectedId);
  if (!run) {
    elements.view.classList.add("hidden");
    elements.empty.classList.remove("hidden");
    state.selectedRun = null;
    return;
  }
  await selectRun(run, { keepTopic: true });
}

function normalizedTopics(run) {
  if (run.experiment?.topics?.length) return run.experiment.topics;
  return (run.experiment?.issues ?? []).map((slug) => ({
    slug,
    label: slug.replaceAll("_", " "),
  }));
}

function renderSelectedRun() {
  const run = state.selectedRun;
  const experiment = run.experiment ?? {};
  const agents = new Map((run.agents ?? []).map((agent) => [agent.id, agent]));
  const topics = normalizedTopics(run);
  elements.badge.textContent = run.status;
  elements.badge.className = `status-badge ${run.status}`;
  elements.time.textContent = formatDate(run.archive?.archived_at);
  elements.meta.textContent = `Seed ${experiment.seed} · ${run.archive?.simulation_id ?? "unknown simulation"}`;

  const progress = run.progress;
  const parts = progressParts(progress);
  elements.runProgress.textContent = "";
  if (parts && (run.status === "running" || run.status === "paused" || parts.done < parts.total)) {
    elements.runProgress.classList.remove("hidden");
    elements.runProgress.classList.toggle("running", run.status === "running");
    elements.runProgress.append(
      progressBarElement(parts, { running: run.status === "running" })
    );
  } else {
    elements.runProgress.classList.add("hidden");
    elements.runProgress.classList.remove("running");
  }
  const writeDone = progress?.completed_writes ?? progress?.completed_rounds;
  const writeTotal = progress?.total_writes ?? progress?.total_rounds;
  const metrics = [
    [run.agents?.length ?? 0, "Agents"],
    [run.threads?.length ?? 0, "Threads"],
    [run.summary?.memory_count ?? run.memories?.length ?? 0, "Memories"],
    [
      Number.isFinite(writeDone) && Number.isFinite(writeTotal)
        ? `${writeDone}/${writeTotal}`
        : topics.length,
      Number.isFinite(writeDone) ? "Writes" : "Topics",
    ],
  ];
  elements.summary.textContent = "";
  metrics.forEach(([value, label]) => {
    const card = document.createElement("div");
    card.className = "metric";
    const number = document.createElement("span");
    number.className = "metric-value";
    number.textContent = value;
    const caption = document.createElement("span");
    caption.className = "metric-label";
    caption.textContent = label;
    card.append(number, caption);
    elements.summary.append(card);
  });

  elements.tabs.textContent = "";
  const allTab = document.createElement("button");
  allTab.type = "button";
  allTab.role = "tab";
  allTab.className = `topic-tab${state.topic == null ? " active" : ""}`;
  allTab.textContent = "All";
  allTab.addEventListener("click", () => {
    state.topic = null;
    renderSelectedRun();
  });
  elements.tabs.append(allTab);
  topics.forEach((topic) => {
    const button = document.createElement("button");
    button.type = "button";
    button.role = "tab";
    button.className = `topic-tab${topic.slug === state.topic ? " active" : ""}`;
    button.textContent = topic.label;
    button.addEventListener("click", () => {
      state.topic = topic.slug;
      renderSelectedRun();
    });
    elements.tabs.append(button);
  });

  const topic = topics.find((item) => item.slug === state.topic);
  elements.context.textContent = "";
  if (topic) {
    const label = document.createElement("strong");
    label.textContent = topic.label;
    elements.context.append(label);
  } else {
    const label = document.createElement("strong");
    label.textContent = "All issues";
    const note = document.createElement("span");
    note.textContent = "Threads from every issue, ordered by forum time.";
    elements.context.append(label, note);
  }

  const threads = (run.threads ?? [])
    .filter((thread) => state.topic == null || thread.issue === state.topic)
    .slice()
    .sort(compareForumTime);
  const scroller = document.querySelector("#main-content");
  const scrollTop = scroller?.scrollTop ?? 0;
  renderThreads(threads, agents, topics);
  if (scroller) scroller.scrollTop = scrollTop;
}

function renderThreads(threads, agents, topics) {
  elements.threads.textContent = "";
  if (!threads.length) {
    const empty = document.createElement("div");
    empty.className = "no-threads";
    empty.textContent = "No completed threads for this topic yet.";
    elements.threads.append(empty);
    return;
  }
  const labels = new Map((topics ?? []).map((topic) => [topic.slug, topic.label]));
  threads.forEach((thread, index) => {
    const section = document.createElement("article");
    section.className = "thread";
    const number = document.createElement("p");
    number.className = "thread-number";
    const issue = labels.get(thread.issue) || thread.issue;
    number.textContent = `Thread ${index + 1} · ${issue} · ${formatForumMinute(thread.root?.forum_minute)}`;
    section.append(number, commentCard(thread.root, agents, true));

    const children = new Map();
    (thread.comments ?? []).forEach((comment) => {
      const bucket = children.get(comment.parent_id) ?? [];
      bucket.push(comment);
      children.set(comment.parent_id, bucket);
    });
    for (const bucket of children.values()) bucket.sort(compareForumTime);
    const replies = document.createElement("div");
    replies.className = "reply-stack";
    appendReplies(thread.root.id, replies, children, agents);
    section.append(replies);
    elements.threads.append(section);
  });
}

function appendReplies(parentId, container, children, agents) {
  (children.get(parentId) ?? []).forEach((comment) => {
    container.append(commentCard(comment, agents, false));
    const nested = document.createElement("div");
    nested.className = "reply-stack";
    appendReplies(comment.id, nested, children, agents);
    if (nested.childElementCount) container.append(nested);
  });
}

function displayName(agent, fallback) {
  return agent.profile?.display_name || agent.username || fallback;
}

function nameInitials(name) {
  const parts = String(name).trim().split(/\s+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts.at(-1)[0]).toUpperCase();
  if (parts[0]) return parts[0].slice(0, 2).toUpperCase();
  return "?";
}

function commentCard(comment, agents, isRoot) {
  const agent = agents.get(comment.author_id) ?? {};
  const group = agent.group ?? "unknown";
  const name = displayName(agent, comment.author_id);
  const card = document.createElement("div");
  card.className = `comment${isRoot ? " root" : ""}`;
  const head = document.createElement("div");
  head.className = "comment-head";
  const avatar = document.createElement("span");
  avatar.className = `avatar ${group}`;
  avatar.textContent = nameInitials(name);
  const author = document.createElement("span");
  author.className = "author";
  author.textContent = name;
  const badge = document.createElement("span");
  badge.className = `group-badge ${group.startsWith("liberal") ? "liberal" : "conservative"}`;
  badge.textContent = group.replaceAll("_", " ");
  head.append(avatar, author, badge);
  const clock = document.createElement("span");
  clock.className = "forum-time";
  clock.textContent = formatForumMinute(comment.forum_minute);
  head.append(clock);
  if (elements.stance.checked && Number.isFinite(comment.stance)) {
    const stance = document.createElement("span");
    stance.className = "stance";
    stance.textContent = `stance ${comment.stance.toFixed(3)}`;
    head.append(stance);
  }
  const text = document.createElement("p");
  text.className = "comment-text";
  text.textContent = comment.text;
  card.append(head, text);
  return card;
}

function formatDate(value) {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? value : date.toLocaleString();
}

function forumStart(run) {
  const raw = run?.archive?.archived_at;
  const date = raw ? new Date(raw) : new Date();
  if (Number.isNaN(date.valueOf())) date.setTime(Date.now());
  date.setHours(9, 0, 0, 0);
  return date;
}

function formatForumMinute(value) {
  const minute = Number(value);
  const offset = Number.isFinite(minute) ? minute : 0;
  const date = new Date(forumStart(state.selectedRun).getTime() + offset * 60_000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function compareForumTime(left, right) {
  const root = left.root ?? left;
  const other = right.root ?? right;
  const delta = (root.forum_minute ?? 0) - (other.forum_minute ?? 0);
  if (delta !== 0) return delta;
  return String(root.id ?? "").localeCompare(String(other.id ?? ""));
}

elements.search.addEventListener("input", (event) => {
  state.query = event.target.value;
  renderRunList();
});
document.querySelectorAll(".filter").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".filter").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    state.statusFilter = button.dataset.status;
    renderRunList();
  });
});
elements.refresh.addEventListener("click", () => loadRuns());
elements.stance.addEventListener("change", () => state.selectedRun && renderSelectedRun());

loadRuns();
state.pollTimer = setInterval(() => loadRuns({ silent: true }), POLL_MS);
