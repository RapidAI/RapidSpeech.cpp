'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const icons = {
    lyrics:'M4 6h16M4 12h8M4 18h6m6-1v-6l5-1m-5 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
    back:'M15 5l-7 7 7 7',
    expand:'M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6',
    shrink:'M10 4v6H4m10-6v6h6m0 4h-6v6M4 14h6v6',
    transcript:'M5 3h14v18H5zM9 8h6M9 12h6M9 16h4',
    note: 'M9 18V5l12-2v13M9 9l12-2M9 18a3.5 3 0 1 1-7 0 3.5 3 0 1 1 7 0M21 16a3.5 3 0 1 1-7 0 3.5 3 0 1 1 7 0',
    mic:'M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1-6 0zM5 10v2a7 7 0 0 0 14 0v-2M12 19v3m-4 0h8',
    sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5',
    moon:'M20 15A9 9 0 0 1 9 3a9 9 0 1 0 11 12Z',
    grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
    sliders:'M3 6h5m4 0h9M3 18h10m4 0h4M3 12h2m4 0h12M8 4h4v4H8zM13 16h4v4h-4zM5 10h4v4H5z',
    dice:'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2ZM7 7h.2M17 7h.2M7 17h.2M17 17h.2M12 12h.2',
    upload:'M12 16V3M7 8l5-5 5 5M4 15v5h16v-5',
    download:'M12 3v13m-5-5 5 5 5-5M4 16v5h16v-5',
    sort:'M3 5h12M3 11h9M3 17h5m10-12v15m-4-4 4 4 4-4',
    search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0M16 16l5 5',
    heart:'M12 21 3.8 13C-2 6.5 6.5-1 12 6c5.5-7 14 0.5 8.2 7Z',
    play:'M6 4v16l14-8z', pause:'M6 4h3v16H6zM15 4h3v16h-3z',
    prev:'M5 5v14M19 5v14L7 12z', next:'M19 5v14M5 5v14l12-7z',
    loop:'M3 11V8a3 3 0 0 1 3-3h14m-3-3 3 3-3 3m4 5v3a3 3 0 0 1-3 3H4m3-3-3 3 3 3',
    volume:'M3 9h4l5-4v14l-5-4H3zM16 9q3 3 0 6M19 5q6 7 0 14',
    mute:'M3 9h4l5-4v14l-5-4H3zM16 9l6 6m0-6-6 6',
    close:'M6 6l12 12M6 18 18 6', reuse:'M4 11a8 8 0 1 1 2 7M4 5v6h6',
    sparkle:'M10 3Q10 12 2 13q8 1 8 9 1-8 9-9-8-1-9-10ZM19 2v7m-3.5-3.5h7'
};
const icon = name => `<svg class="icon i-${name}" viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
all('[data-icon]').forEach(el => el.insertAdjacentHTML('afterbegin', icon(el.dataset.icon)));
const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const player = $('player');
let jobs = [], selected = '', playing = '', filter = 'all', oldest = false, mode = '';
let models = {ttm:[], tts:null, asr:null}, toastTimer, pollTimer, version = 0;
const liked = new Set(JSON.parse(localStorage.getItem('studio.likes') || '[]'));
const find = id => jobs.find(job => job.id === id);
const ready = job => job?.status === 'done';
const title = p => p.title?.trim() || [...(p.input || p.style || p.lyrics || '').trim()].slice(0, 26).join('') || '未命名';
const audioUrl = job => '/api/studio/audio/' + encodeURIComponent(job.id);
const time = seconds => [Math.floor(seconds / 60), Math.floor(seconds % 60)].map(n => String(n).padStart(2, '0')).join(':');
const pretty = name => name.replace(/\.gguf$/i, '').replace(/^xasr/i,'X-ASR').replace(/^sense-voice-small/i,'SenseVoice Small').replace(/^ace-music-v1-flash/i, 'ACE Music V1 Flash')
    .replace(/^kokoro-v1_1-zh/i, 'Kokoro 1.1 中文').replace(/-(q\d[\w]*|f16)$/i, (_, type) => ' · ' + type.toUpperCase());

function toast(text) {
    $('toast').textContent = text;
    $('toast').hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $('toast').hidden = true, 3600);
}

async function api(path, options) {
    const response = await fetch('/api/' + path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.message || response.statusText);
    return data;
}

function showPane(pane) {
    if (pane !== 'lyrics' && !$('lyricView').hidden) closeLyrics();
    all('[data-pane]').forEach(b => b.classList.toggle('active', b.dataset.pane === (pane === 'lyrics' ? 'detail' : pane)));
    all('.panel').forEach(el => el.classList.toggle('shown', el.id === (pane === 'lyrics' ? 'lyricView' : pane)));
}
all('[data-pane]').forEach(b => b.onclick = () => showPane(b.dataset.pane));
showPane('edit');

function setTheme(light) {
    document.documentElement.classList.toggle('light', light);
    $('theme').innerHTML = icon(light ? 'moon' : 'sun');
    localStorage.setItem('studio.theme', light ? 'light' : 'dark');
    drawWave();
}
$('theme').onclick = () => setTheme(!document.documentElement.classList.contains('light'));

// Each work gets a stable, locally drawn landscape or voice print.
const covers = new Map();
function artwork(job) {
    if (covers.has(job.id)) return covers.get(job.id);
    const speech = job.params.type !== 'ttm';
    const palettes = speech ? [
        ['#43226a','#c3affe','#edb9ff'], ['#163d59','#48aec3','#c2fbe8'], ['#852e59','#fd9984','#ffe5c6']
    ] : [
        ['#cf5462','#ffcb82','#fd895d','#bc4e52','#622d45','#271b33'],
        ['#293b69','#e4bfff','#a48ada','#5a538f','#313a6a','#141937'],
        ['#338089','#ffebae','#83c7aa','#438780','#254c54','#102936'],
        ['#1f355b','#a8d5ef','#698eb7','#356587','#143755','#091b31']
    ];
    let seed = Number(job.id.slice(-8));
    const random = () => (seed = Math.imul(seed,1664525) + 1013904223 >>> 0) / 4294967296;
    const colors = palettes[seed % palettes.length];
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 400;
    const c = canvas.getContext('2d');
    const sky = c.createLinearGradient(0,0,0,speech ? 460 : 248);
    sky.addColorStop(0, colors[0]);
    sky.addColorStop(1, colors[1]);
    c.fillStyle = sky;
    c.fillRect(0,0,640,400);
    if (speech) {
        c.strokeStyle = colors[2];
        for (let i = 0; i < 65; ++i) {
            c.globalAlpha = .25 + i / 120;
            c.beginPath();
            for (let x = 0; x <= 640; ++x) {
                const a = Math.sin(x / 82 + seed % 10 + i * .035) * 65;
                const b = Math.cos(x / 51 - i * .016) * 40;
                c.lineTo(x, 135 + 2*i + a + b);
            }
            c.stroke();
        }
        c.globalAlpha = 1;
    } else {
        c.fillStyle = '#fff3ce';
        c.beginPath();
        c.arc(230 + 170*random(), 128 + 24*random(), 60, 0, 2*Math.PI);
        c.fill();
        for (let i = 0; i < 4; ++i) {
            c.fillStyle = colors[i + 2];
            c.beginPath();
            c.moveTo(0,400);
            let ridge = 0;
            const phase = random()*6;
            for (let x = 0; x <= 640; ++x) {
                ridge = .98*ridge + (random()-.5)*5;
                const y = 158 + 48*i + 28*Math.sin(phase+x/78) + 15*Math.cos(x/27 + i) + ridge;
                c.lineTo(x, y);
                if (i >= 2 && random() > .68) {
                    const h = random() * (i === 2 ? 20 : 57);
                    for (let k = 0; k < 4; k++) {
                        c.lineTo(x + k*1.3, y - k*h/5);
                        c.lineTo(x, y - (k+2)*h/5);
                        c.lineTo(x - k*1.3, y - k*h/5);
                    }
                    c.lineTo(x, y);
                }
            }
            c.lineTo(640,400);
            c.fill();
        }
    }
    const image = c.getImageData(0,0,640,400);
    for (let i = 0; i < image.data.length; i += 4) {
        const grain = (random()-.5)*23;
        for (let j = 0; j < 3; ++j) image.data[i+j] += grain;
    }
    c.putImageData(image,0,0);
    const html = `<img class="art" alt="" loading="lazy" src="${canvas.toDataURL('image/jpeg', .86)}">`;
    covers.set(job.id,html);
    return html;
}

const stages = {transcribing:'正在转录',queued:'排队中',loading:'加载模型',planning:'规划歌曲',composing:'作曲',rendering:'渲染音乐',
    decoding:'解码音频',speaking:'合成语音',saving:'保存中',cancelled:'已取消',cancelling:'正在取消',failed:'生成失败'};
function status(job) {
    if (job.status !== 'running') return stages[job.status] || '';
    return (stages[job.stage] || '生成中') + (job.total ? ` · ${job.step} / ${job.total}${job.stage === 'transcribing' ? ' 秒' : ''}` : '');
}

function visibleJobs() {
    const q = $('search').value.trim().toLowerCase();
    const rows = jobs.filter(({id,params:p,text}) => (filter === 'all' || filter === p.type || (filter === 'liked' && liked.has(id)))
        && [p.title,p.model,p.input,p.style,p.lyrics,p.seed,text].join(' ').toLowerCase().includes(q));
    return oldest ? rows.reverse() : rows;
}

function renderList() {
    const rows = visibleJobs();
    $('count').textContent = jobs.filter(ready).length;
    let day = '';
    $('list').innerHTML = rows.map(job => {
        const p = job.params;
        const date = new Date(job.created).toLocaleDateString('zh-CN');
        const label = date === new Date().toLocaleDateString('zh-CN') ? '今天' : date;
        const header = day === date ? '' : `<div class="day">${label}</div>`;
        day = date;
        const active = job.id === playing && !player.paused;
        return header + `<div class="row ${selected === job.id ? 'selected' : ''} ${active ? 'playing' : ''}" data-id="${job.id}">
            <button class="cover" title="播放或暂停">${artwork(job)}${ready(job) ? icon(active ? 'pause' : 'play') : ''}</button>
            <button class="rowtext"><b>${escapeHtml(title(p))}</b><small>${icon(p.type === 'ttm' ? 'note' : p.type === 'asr' ? 'transcript' : 'mic')}
                <span>${ready(job) ? escapeHtml(pretty(p.model)) : status(job)}</span></small></button>
            <time>${ready(job) ? time(job.duration) : ''}</time>
            <button class="heartBtn ${liked.has(job.id) ? 'liked' : ''}" title="收藏作品">${icon('heart')}</button>
        </div>`;
    }).join('') || `<div class="empty">${icon('note')}${jobs.length ? '没有匹配的作品' : '还没有作品<br>音乐、语音和转录都会显示在这里'}</div>`;
}

function renderDetail() {
    const job = find(selected);
    $('showLyrics').hidden = !ready(job) || !songLines(job).length;
    $('favorite').hidden = !job;
    $('favorite').classList.toggle('liked', liked.has(selected));
    if (!job) {
        $('inspector').innerHTML = `<div class="empty">${icon('sliders')}选择作品查看详情</div>`;
        return;
    }
    const p = job.params;
    const part = (key,value) => value ? `<div class="caption">${key}</div><p>${escapeHtml(value)}</p>` : '';
    const done = ready(job);
    const cancel = ['running','queued'].includes(job.status);
    $('inspector').innerHTML = `${artwork(job)}<h3>${escapeHtml(title(p))}</h3>
        <small>${escapeHtml(pretty(p.model))}${p.type === 'asr' ? (p.stream ? ' · 流式识别' : ' · 非流式转录') : '　Seed ' + p.seed}</small>
        <div class="buttons">
            ${done ? `<a href="${audioUrl(job)}" download="${escapeHtml(title(p))}.wav">${icon('download')}下载 WAV</a>` : ''}
            ${cancel ? '<button id="cancel">取消任务</button>' : ''}
            <button id="reuse">${icon('reuse')}${p.type === 'asr' ? '重新转录' : '复用参数'}</button>
        </div>
        ${done ? `<div class="stats"><div><small>时长</small><b>${time(job.duration)}</b></div>
            <div><small>采样率</small><b>${job.rate / 1000} kHz</b></div><div><small>声道</small><b>${job.channels === 2 ? '立体声' : '单声道'}</b></div></div>`
            : `<p class="${job.error ? 'error' : ''}">${status(job)} ${escapeHtml(job.error)}</p>`}
        ${done && p.type === 'asr' ? transcriptPanel(job) : ''}
        ${done && p.type !== 'asr' && models.asr ? '<button class="link" id="sendAsr">' + icon('transcript') + '转录此音频</button>' : ''}
        ${part('音乐描述', p.style)}${part('歌词', p.lyrics)}${part('朗读文本', p.input)}
        ${part('音色', p.pack || (p.reference ? '参考音频' : p.arch === 'kokoro' ? '' : p.voice))}
        ${done && !p.stream ? part('推理信息', `${job.backend} · 耗时 ${job.elapsed.toFixed(1)} 秒 · RTF ${(job.elapsed/job.duration).toFixed(2)}`) : ''}
        <a class="export" href="data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(p,null,2))}" download="studio-${job.id}.json">${icon('download')}导出参数 JSON</a>`;
    const asr = p.type === 'asr';
    if (asr) document.querySelector('#inspector .export').hidden = true;
    if (asr && !done) $('reuse').hidden = true;
    $('reuse').onclick = () => asr ? useSource(job) : reuse(p);
    if ($('sendAsr')) $('sendAsr').onclick = () => useSource(job);
    if (asr && done) bindTranscript(job);
    if (cancel) $('cancel').onclick = async () => {
        try {
            await api('studio/jobs/' + job.id + '/cancel',{method:'POST'});
            await refresh();
        } catch (e) { toast(e.message); }
    };
}

function favorite(id) {
    if (liked.has(id)) liked.delete(id);
    else liked.add(id);
    localStorage.setItem('studio.likes', JSON.stringify([...liked]));
    renderList();
    renderDetail();
}
$('favorite').onclick = () => favorite(selected);
$('search').oninput = renderList;
$('sort').onclick = () => {
    oldest = !oldest;
    $('sort').innerHTML = icon('sort') + (oldest ? '最早优先' : '最新优先');
    renderList();
};
all('[data-filter]').forEach(b => b.onclick = () => {
    filter = b.dataset.filter;
    all('[data-filter]').forEach(el => el.classList.toggle('active', el === b));
    renderList();
});
$('list').onclick = event => {
    const row = event.target.closest('.row');
    if (!row) return;
    const job = find(row.dataset.id);
    if (event.target.closest('.heartBtn')) return favorite(job.id);
    selected = job.id;
    if (ready(job) && event.target.closest('.cover')) toggleTrack(job);
    else {
        if (player.paused && ready(job)) setTrack(job);
        showPane('detail');
    }
    renderList();
    renderDetail();
    $('inspector').scrollTop = 0;
};

// Lyric timing belongs to the playing track, independently of the selected
// library row. Only the text is persisted in older Studio song metadata.
let lyricState = null;
const timingCache = new Map();
function songLines(job) {
    if (job?.params.type !== 'ttm' || !job.params.lyrics) return [];
    const lines = [];
    for (const raw of job.params.lyrics.split(/\r?\n/)) {
        let text = raw.trim();
        if (!text || /^\[.*\]$/.test(text)) continue;
        const stamp = text.match(/^\[(\d{1,3}):([0-5]\d(?:\.\d{1,3})?)\]/);
        if (stamp) text = text.slice(stamp[0].length).trim();
        if (text) lines.push({text, start:stamp ? Number(stamp[1])*60 + Number(stamp[2]) : null});
    }
    return lines;
}

// Keep measured onsets fixed. Interpolate interior gaps and use the median
// seconds per line at either end so long instrumental intros stay visible.
function lineTimes(lines, duration, matches) {
    const anchors = [];
    for (const match of matches) {
        if (Number.isInteger(match.line) && match.line >= 0 && match.line < lines.length &&
            Number.isFinite(match.start) && match.start >= 0 && match.start < duration &&
            (!anchors.length || (match.line > anchors.at(-1).line && match.start > anchors.at(-1).start))) {
            anchors.push(match);
        }
    }
    if (anchors.length < Math.min(2,lines.length)) {
        return {times:lines.map((_,i)=>duration*i/lines.length), label:'估算时间'};
    }
    const intervals = [];
    const times = new Array(lines.length);
    for (let i = 0; i < anchors.length; i++) {
        const a = anchors[i], b = anchors[i+1];
        times[a.line] = a.start;
        if (!b) break;
        const step = (b.start - a.start)/(b.line - a.line);
        intervals.push(step);
        for (let j = a.line+1; j < b.line; j++) times[j] = a.start + (j-a.line)*step;
    }
    intervals.sort((a,b)=>a-b);
    const pace = intervals[Math.floor(intervals.length/2)] || duration/lines.length;
    const first = anchors[0], last = anchors.at(-1);
    const before = Math.min(pace, first.start / (first.line || 1));
    const after = Math.min(pace, (duration-last.start)/(lines.length-last.line));
    for (let i = 0; i < first.line; i++) times[i] = first.start - (first.line-i)*before;
    for (let i = last.line+1; i < lines.length; i++) times[i] = last.start + (i-last.line)*after;
    return {times,label:anchors.length === lines.length ? '自动对齐' : '自动对齐 · 部分估算'};
}

function prepareLyrics(job) {
    clearTimeout(lyricState?.followTimer);
    const lines = songLines(job);
    $('lyricToggle').hidden = !lines.length;
    if (!lines.length) {
        lyricState = null;
        if (!$('lyricView').hidden) {
            closeLyrics();
            showPane('detail');
        }
        return;
    }
    const state = lyricState = {job,lines,index:-2,offset:Number(localStorage.getItem('studio.lyric.' + job.id)) || 0};
    const stamps = lines.map(({start},line)=>({start,line}));
    const embedded = lines.every((l,i)=>l.start !== null && l.start < job.duration && (!i || l.start > lines[i-1].start));
    const initial = lineTimes(lines,job.duration,embedded ? stamps : []);
    state.times = initial.times;
    state.label = embedded ? '时间戳' : initial.label;
    state.embedded = embedded;
    if (!$('lyricView').hidden) openLyrics();
}

async function alignLyrics(state) {
    if (state.requested || state.embedded || models.asr?.arch !== 'SenseVoiceSmall') return;
    state.requested = true;
    const id = state.job.id;
    state.label = '正在对齐…';
    $('syncStatus').textContent = state.label;
    try {
        if (!timingCache.has(id)) timingCache.set(id,api('studio/lyrics/' + id));
        const timing = lineTimes(state.lines,state.job.duration,await timingCache.get(id));
        state.times = timing.times;
        state.label = timing.label;
    } catch {
        timingCache.delete(id);
        state.label = '估算时间';
        state.requested = false;
    }
    if (state === lyricState) {
        $('syncStatus').textContent = state.label;
        updateLyricPosition(true);
    }
}

function openLyrics() {
    const state = lyricState;
    if (!state) return;
    state.dismissed = false;
    $('detail').hidden = true;
    $('lyricView').hidden = false;
    $('lyricToggle').setAttribute('aria-pressed','true');
    showPane('lyrics');
    if ($('lyricScroll').dataset.song !== state.job.id) {
        $('songArt').innerHTML = artwork(state.job);
        $('songName').textContent = title(state.job.params);
        $('songName').title = title(state.job.params);
        $('songModel').textContent = pretty(state.job.params.model);
        $('lyricScroll').dataset.song = state.job.id;
        $('lyricScroll').innerHTML = '<div id="intro">前奏</div>' +
            state.lines.map(({text},i)=>'<button data-line="' + i + '">' + escapeHtml(text) + '</button>').join('');
    }
    $('syncStatus').textContent = state.label;
    $('followLyrics').hidden = true;
    updateLyricPosition(true);
    alignLyrics(state);
}
function closeLyrics() {
    if (lyricState) lyricState.dismissed = true;
    $('lyricView').hidden = true;
    $('detail').hidden = false;
    $('lyricToggle').setAttribute('aria-pressed','false');
    expandLyrics(false);
}
function expandLyrics(expanded) {
    document.querySelector('main').classList.toggle('expanded',expanded);
    $('expandLyrics').innerHTML = icon(expanded ? 'shrink' : 'expand');
    $('expandLyrics').title = expanded ? '收起歌词' : '展开歌词';
    updateLyricPosition(true);
}
function updateLyricPosition(force = false) {
    const s = lyricState;
    if (!s || $('lyricView').hidden) return;
    let index = -1;
    const seconds = player.currentTime - s.offset;
    while (index+1 < s.times.length && s.times[index+1] <= seconds + .001) ++index;
    if (s.index === index && !force) return;
    s.index = index;
    const area = $('lyricScroll');
    $('offset').textContent = (s.offset > 0 ? '+' : '') + s.offset.toFixed(1) + ' s';
    $('intro').hidden = s.times[0] + s.offset <= .001;
    for (let i = 0; force && i < s.times.length; i++) {
        area.children[i+1].title = '跳转到 ' + time(Math.max(0,Math.min(s.job.duration, s.times[i]+s.offset)));
    }
    const current = area.children[index+1];
    area.querySelector('[aria-current]')?.removeAttribute('aria-current');
    current.setAttribute('aria-current','true');
    if (!$('followLyrics').hidden) return;
    area.scrollTo({top:current.offsetTop + current.offsetHeight/2 - area.clientHeight/2,
        behavior:force || matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'});
}
function resumeFollow() {
    $('followLyrics').hidden = true;
    updateLyricPosition(true);
}
for (const event of ['wheel','touchmove']) {
    $('lyricScroll').addEventListener(event,()=>{
        if (!lyricState) return;
        $('followLyrics').hidden = false;
        clearTimeout(lyricState.followTimer);
        lyricState.followTimer = setTimeout(resumeFollow,4500);
    },{passive:true});
}
$('followLyrics').onclick = resumeFollow;
$('lyricScroll').onclick = event => {
    const line = event.target.closest('[data-line]');
    if (!line || !lyricState) return;
    const s = lyricState;
    player.currentTime = Math.max(0,Math.min(s.job.duration-.01,s.times[Number(line.dataset.line)]+s.offset));
    resumeFollow();
    if (player.paused) toggleTrack(s.job);
};
for (const [id,delta] of [['earlier',-.5],['later',.5],['offset',0]]) {
    $(id).onclick = () => {
        const s = lyricState;
        if (!s) return;
        s.offset = delta ? Math.max(-30,Math.min(30,s.offset+delta)) : 0;
        localStorage.setItem('studio.lyric.' + s.job.id,String(s.offset));
        resumeFollow();
    };
}
$('expandLyrics').onclick = () => expandLyrics(!document.querySelector('main').classList.contains('expanded'));
$('backDetails').onclick = () => {
    selected = playing;
    showPane('detail');
    renderList();
    renderDetail();
};
$('showLyrics').onclick = () => {
    const job = find(selected);
    if (playing !== selected) toggleTrack(job);
    openLyrics();
};
$('lyricToggle').onclick = () => $('lyricView').hidden ? openLyrics() : $('backDetails').click();
document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !$('lyricView').hidden && !$('picker').open) {
        if (document.querySelector('main').classList.contains('expanded')) expandLyrics(false);
        else $('backDetails').click();
    }
});
new ResizeObserver(()=>updateLyricPosition(true)).observe($('lyricScroll'));

function drawWave() {
    const canvas = $('wave');
    const peaks = find(playing)?.peaks || [];
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const pos = player.duration ? player.currentTime / player.duration : 0;
    canvas.width = w * devicePixelRatio;
    canvas.height = h * devicePixelRatio;
    const ctx = canvas.getContext('2d');
    ctx.scale(devicePixelRatio,devicePixelRatio);
    const styles = getComputedStyle(document.documentElement);
    const done = styles.getPropertyValue('--accent'), rest = styles.getPropertyValue('--dim');
    for (let x = 0; x < w; x += 4) {
        const value = peaks[Math.floor(x / w * peaks.length)] || 0;
        const bar = Math.max(2, Math.sqrt(value / 255) * h);
        ctx.fillStyle = x < pos*w ? done : rest;
        ctx.fillRect(x,(h-bar)/2,2.5,bar);
    }
    $('seek').value = pos * 1000;
    $('current').textContent = time(player.currentTime || 0);
}
function setTrack(job) {
    if (!job || playing === job.id) return;
    playing = job.id;
    prepareLyrics(job);
    player.src = audioUrl(job);
    $('thumb').innerHTML = artwork(job);
    $('track').innerHTML = `<b>${escapeHtml(title(job.params))}</b><small>${escapeHtml(pretty(job.params.model))}</small>`;
    $('duration').textContent = time(job.duration);
    drawWave();
}
function toggleTrack(job) {
    if (!job) return;
    if (playing === job.id && !player.paused) return player.pause();
    setTrack(job);
    player.play().catch(e => { if (e.name !== 'AbortError') toast('播放失败，请检查音频文件'); });
}
function skip(delta) {
    const rows = visibleJobs().filter(ready);
    if (!rows.length) return;
    const i = rows.findIndex(j => j.id === playing);
    const job = rows[i < 0 ? 0 : (i + delta + rows.length) % rows.length];
    if (job.id === playing) player.currentTime = 0;
    else toggleTrack(job);
    selected = job.id;
    renderList();
    renderDetail();
}
$('play').onclick = () => toggleTrack(find(playing));
$('next').onclick = () => skip(1);
$('prev').onclick = () => skip(-1);
$('loop').onclick = () => $('loop').classList.toggle('active', player.loop = !player.loop);
$('mute').onclick = () => player.muted = !player.muted;
$('volume').oninput = () => {
    player.muted = false;
    player.volume = Number($('volume').value);
};
$('seek').oninput = () => {
    if (player.duration) player.currentTime = player.duration * Number($('seek').value) / 1000;
};
$('now').onclick = () => {
    selected = playing;
    showPane('detail');
    renderList();
    renderDetail();
};
player.ontimeupdate = () => {
    drawWave();
    updateLyricPosition();
};
player.addEventListener('seeking', () => updateLyricPosition(true));
player.addEventListener('play', () => {
    if (lyricState && !lyricState.dismissed && $('lyricView').hidden) openLyrics();
});
player.onplay = player.onpause = () => {
    $('play').innerHTML = icon(player.paused ? 'play' : 'pause');
    $('play').title = player.paused ? '播放' : '暂停';
    renderList();
};
player.onvolumechange = () => $('mute').innerHTML = icon(player.muted || !player.volume ? 'mute' : 'volume');
player.volume = Number($('volume').value);
window.onresize = drawWave;

function stamp(seconds) {
    return new Date(Math.round(seconds*1000)).toISOString().slice(11,23).replace('.',',');
}
function transcriptPanel(job) {
    const srt = job.segments.map((part,i) => [i + 1, stamp(part.start) + ' --> ' + stamp(part.end), part.text].join('\n')).join('\n\n');
    const download = (format, body) => '<a class="link" download="transcript-' + job.id + '.' + format +
        '" href="data:text/plain;charset=utf-8,' + encodeURIComponent(body) + '">' + icon('download') + format.toUpperCase() + '</a>';
    return '<div class="line caption"><strong>转录文本</strong><button class="link" id="copyText">复制全文</button></div>' +
        '<div id="segments">' + job.segments.map((part,i) => '<button data-segment="' + i + '"><time>' +
        time(part.start) + '</time><span>' + escapeHtml(part.text) + '</span></button>').join('') + '</div>' +
        '<div class="line exports">' + download('txt',job.text) + download('srt',srt + '\n') + '</div>' +
        '<div class="buttons"><button id="toVoice">转为语音</button><button id="toLyrics">用作歌词</button></div>';
}
function bindTranscript(job) {
    $('copyText').onclick = async () => {
        try {
            await navigator.clipboard.writeText(job.text);
            toast('已复制全文');
        } catch { toast('请选中文字手动复制'); }
    };
    all('[data-segment]').forEach(button => button.onclick = () => {
        setTrack(job);
        player.currentTime = job.segments[Number(button.dataset.segment)].start;
        player.play().catch(() => toast('请点击播放'));
    });
    function transfer(type,field) {
        const box = $(field);
        const next = (box.value.trim() ? box.value + '\n' : '') + job.text;
        if (next.length > box.maxLength) return toast('文字超过输入上限，请复制需要的片段');
        changeMode(type);
        if (field === 'lyrics') {
            $('instrumental').checked = false;
            $('instrumental').onchange();
        }
        box.value = next;
        showPane('edit');
        box.focus();
        box.setSelectionRange(next.length,next.length);
    }
    $('toVoice').onclick = () => transfer('tts','input');
    $('toLyrics').onclick = () => transfer('ttm','lyrics');
}

let localFile, objectUrl, recorder, recordingTimer;
function sources() {
    const source = $('source');
    const before = source.value;
    source.replaceChildren(new Option('上传文件或录音',''));
    for (const job of jobs.filter(ready)) {
        source.add(new Option(title(job.params) + ' · ' + time(job.duration),job.id));
    }
    if (ready(find(before))) source.value = before;
}
function updateSource() {
    const job = find($('source').value);
    $('localAudio').hidden = !!job;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = !job && localFile ? URL.createObjectURL(localFile) : '';
    $('preview').pause();
    $('preview').hidden = !job && !objectUrl;
    if (!$('preview').hidden) $('preview').src = job ? audioUrl(job) : objectUrl;
    $('audioInfo').textContent = job ? '来自作品库 · ' + title(job.params) : localFile?.name || '也可从上方选择作品库中的音频';
}
function useSource(job) {
    changeMode('asr');
    setRecognition(false);
    stopRecording();
    $('source').value = job.id;
    $('title').value = job.params.type === 'asr' ? title(job.params) : ('转录 · ' + title(job.params)).slice(0,60);
    updateSource();
    showPane('edit');
}
$('source').onchange = updateSource;
$('preview').onplay = () => player.pause();
player.addEventListener('play', () => $('preview').pause());
$('pickAudio').onclick = () => $('audioFile').click();
$('audioFile').onchange = () => {
    if (!$('audioFile').files.length) return;
    localFile = $('audioFile').files[0];
    $('audioFile').value = '';
    updateSource();
};
function stopRecording() {
    if (recorder?.state === 'recording') recorder.stop();
    recorder?.stream.getTracks().forEach(track => track.stop());
    clearInterval(recordingTimer);
}
window.addEventListener('pagehide', stopRecording);
$('record').onclick = async () => {
    if (recorder?.state === 'recording') return stopRecording();
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder)
        return toast('录音需要支持麦克风的浏览器和本机或 HTTPS 连接');
    $('record').disabled = true;
    let stream;
    try {
        player.pause();
        $('preview').pause();
        stream = await navigator.mediaDevices.getUserMedia({audio:true});
        if (mode !== 'asr' || streaming || $('source').value) {
            stream.getTracks().forEach(t => t.stop());
            return;
        }
        const chunks = [];
        const session = new MediaRecorder(stream);
        session.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
        session.onstop = () => {
            stream.getTracks().forEach(t => t.stop());
            clearInterval(recordingTimer);
            recorder = null;
            $('record').innerHTML = icon('mic') + '开始录音';
            $('record').classList.remove('recording');
            $('pickAudio').disabled = $('source').disabled = false;
            if (!liveSession) $('generate').disabled = !$('warning').hidden;
            if (!chunks.length) return toast('未录到声音，请重试');
            localFile = new File(chunks,'录音 ' + new Date().toLocaleTimeString('zh-CN'),{type:session.mimeType});
            updateSource();
        };
        session.start();
        recorder = session;
        $('generate').disabled = $('source').disabled = $('pickAudio').disabled = true;
        $('record').classList.add('recording');
        const start = performance.now();
        const tick = () => {
            const elapsed = (performance.now()-start)/1000;
            $('record').textContent = '停止录音 · ' + time(elapsed);
            if (elapsed >= 1799) stopRecording();
        };
        tick();
        recordingTimer = setInterval(tick,250);
    } catch {
        stream?.getTracks().forEach(t => t.stop());
        toast('无法开始录音，请检查麦克风权限');
    } finally { $('record').disabled = false; }
};

async function transcriptionRequest(params) {
    const job = find($('source').value);
    let file = localFile;
    if (job) {
        if (job.duration > 1800) throw Error('音频超过 30 分钟');
        const response = await fetch(audioUrl(job));
        if (!response.ok) throw Error('读取作品失败');
        file = await response.blob();
    }
    if (!file) throw Error('请选择音频文件、录音或已有作品');
    if (!params.title) {
        const name = job ? title(job.params) : file.name.replace(/\.[a-z0-9]+$/i,'');
        params.title = '转录 · ' + [...name].slice(0,54).join('');
    }
    params.rate = models.asr.rate;
    return audioRequest(params,file,true);
}

let streaming = false, liveSession = null, liveRecording = null;
const recognitionDrafts = {offline:'',live:''};
function setRecognition(next) {
    if (next !== streaming) {
        recognitionDrafts[streaming ? 'live' : 'offline'] = $('title').value;
        $('title').value = recognitionDrafts[next ? 'live' : 'offline'];
        if (next) {
            stopRecording();
            $('preview').pause();
        } else finishLive();
    }
    streaming = next;
    $('recognition').hidden = streaming;
    $('live').hidden = !streaming;
    $('offlineMode').classList.toggle('active', !streaming);
    $('streamMode').classList.toggle('active', streaming);
    for (const id of ['offlineMode','streamMode']) $(id).setAttribute('aria-pressed', $(id).classList.contains('active'));
    const model = streaming ? models.stream : models.asr;
    $('model').replaceChildren(...(model ? [new Option(pretty(model.name),model.name)] : []));
    $('warning').hidden = !!model;
    $('warning').textContent = streaming ? '请用 --asr-stream-model 加载 X-ASR' : '请用 --asr-model 加载转录模型';
    if (streaming) updateLiveControls();
    else {
        $('generate').innerHTML = icon('transcript') + '开始转录';
        $('generate').classList.remove('listening');
        $('generate').disabled = !model || !!recorder;
    }
}
$('offlineMode').onclick = () => setRecognition(false);
$('streamMode').onclick = () => setRecognition(true);

function updateLiveControls() {
    const active = liveSession?.state === 'listening';
    $('chunk').disabled = !!liveSession;
    $('liveText').readOnly = !!liveSession || !liveRecording;
    $('copyLive').disabled = !$('liveText').value.trim();
    $('saveLive').disabled = !!liveSession || !liveRecording || $('copyLive').disabled;
    $('liveState').classList.toggle('listening',active);
    if (mode !== 'asr' || !streaming) return;
    $('generate').disabled = !models.stream || liveSession?.state === 'finishing';
    $('generate').classList.toggle('listening',active);
    $('generate').innerHTML = icon('mic') + (active ? '结束识别' : liveSession ? (liveSession.state === 'finishing' ? '正在收尾' : '取消连接') : '开始流式识别');
}
function releaseMic(session) {
    clearInterval(session.timer);
    session.stream?.getTracks().forEach(t => t.stop());
    session.input?.disconnect();
    session.node?.disconnect();
    if (session.context && session.context.state !== 'closed') session.context.close().catch(()=>{});
}
function closeLive(session, message) {
    if (session !== liveSession) return;
    liveSession = null;
    clearTimeout(session.deadline);
    releaseMic(session);
    session.socket?.close();
    $('liveState').textContent = message;
    updateLiveControls();
}
function finishLive() {
    const session = liveSession;
    if (!session || session.state === 'finishing') return;
    if (session.state !== 'listening') return closeLive(session,'已取消');
    session.state = 'finishing';
    $('liveState').textContent = '等待最终结果';
    updateLiveControls();
    session.node.port.postMessage('flush');
    session.deadline = setTimeout(()=>closeLive(session,'等待最终结果超时'),20000);
}
window.addEventListener('pagehide', () => {
    if (liveSession) closeLive(liveSession,'已停止');
});

// AudioContext resamples the input to 16 kHz. Send 80 ms blocks to the
// encoder and flush the last, possibly shorter block before EOS.
const micProcessor = `
class StudioMic extends AudioWorkletProcessor {
    constructor() {
        super();
        this.buf = new Int16Array(1280);
        this.n = 0;
        this.port.onmessage = () => {
            this.done = true;
            if (this.n) this.port.postMessage(this.buf.slice(0, this.n));
            this.port.postMessage(null);
        };
    }
    process(inputs) {
        if (this.done) return false;
        const channel = inputs[0][0];
        if (channel) {
            for (const sample of channel) {
                this.buf[this.n++] = Math.round(32767 * Math.min(1, Math.max(-1, sample)));
                if (this.n === this.buf.length) {
                    this.port.postMessage(this.buf);
                    this.n = 0;
                }
            }
        }
        return true;
    }
}
registerProcessor('studio-mic', StudioMic);
`;

async function startLive() {
    if (!models.stream || liveSession) return;
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode)
        return toast('请通过本机地址或 HTTPS 使用麦克风');
    if (liveRecording && !confirm('上次识别尚未保存，继续开始新的识别？')) return;
    player.pause();
    $('preview').pause();
    const session = {state:'connecting', blocks:[], samples:0};
    liveSession = session;
    $('liveState').textContent = '正在连接';
    updateLiveControls();
    try {
        // A capture-only graph should advance even with no speaker device.
        const options = {sampleRate:16000};
        if ('sinkId' in AudioContext.prototype) options.sinkId = {type:'none'};
        const ctx = new AudioContext(options);
        session.context = ctx;
        await ctx.resume();
        if (liveSession !== session) return;
        const url = URL.createObjectURL(new Blob([micProcessor],{type:'text/javascript'}));
        try { await ctx.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
        if (liveSession !== session) return;
        session.stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1}});
        if (liveSession !== session) return releaseMic(session);
        const address = new URL('/asr/stream', location.href);
        address.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        address.port = models.stream.ws_port;
        address.searchParams.set('chunk_len',$('chunk').value);
        const socket = session.socket = new WebSocket(address);
        session.deadline = setTimeout(()=>closeLive(session,'连接超时'),12000);
        socket.onerror = () => closeLive(session,'连接失败，请检查流式服务');
        socket.onclose = () => closeLive(session,'识别连接已断开');
        socket.onmessage = event => {
            if (liveSession !== session) return;
            const msg = JSON.parse(event.data);
            if (msg.type === 'error') return closeLive(session,msg.error);
            if (msg.type === 'ready') {
                clearTimeout(session.deadline);
                session.state = 'listening';
                liveRecording = null;
                $('liveText').value = '';
                $('liveState').textContent = '正在聆听 · 00:00';
                updateLiveControls();
                const node = session.node = new AudioWorkletNode(ctx,'studio-mic');
                node.port.onmessage = ({data}) => {
                    if (liveSession !== session || socket.readyState !== WebSocket.OPEN) return;
                    if (data === null) {
                        releaseMic(session);
                        socket.send(JSON.stringify({type:'eos'}));
                        return;
                    }
                    if (socket.bufferedAmount > 320000) return closeLive(session,'网络拥塞，识别已停止');
                    socket.send(data);
                    session.blocks.push(data);
                    session.samples += data.length;
                    if (session.samples >= 1799*16000) finishLive();
                };
                node.onprocessorerror = () => closeLive(session,'麦克风音频处理失败');
                session.input = ctx.createMediaStreamSource(session.stream);
                session.input.connect(node);
                node.connect(ctx.destination);
                session.stream.getAudioTracks()[0].onended = finishLive;
                let lastSamples = 0, lastChange = performance.now();
                session.timer = setInterval(()=>{
                    if (session.samples !== lastSamples) {
                        lastSamples = session.samples;
                        lastChange = performance.now();
                    }
                    if (performance.now() - lastChange > 5000)
                        return closeLive(session,'未收到音频，请检查麦克风');
                    if (session.state === 'listening') $('liveState').textContent = '正在聆听 · ' + time(session.samples/16000);
                },250);
            } else if (msg.type === 'partial' || msg.type === 'final') {
                $('liveText').value = msg.text || '';
                $('liveText').scrollTop = $('liveText').scrollHeight;
                if (msg.type === 'final') {
                    if (session.blocks.length) liveRecording = new Blob(session.blocks);
                    closeLive(session,msg.text ? '识别完成 · ' + time(session.samples/16000) : '未识别到语音');
                } else updateLiveControls();
            }
        };
    } catch {
        closeLive(session,'无法开始识别，请检查麦克风和浏览器权限');
    }
}
$('liveText').oninput = updateLiveControls;
$('copyLive').onclick = async () => {
    try { await navigator.clipboard.writeText($('liveText').value); toast('已复制文字'); }
    catch { $('liveText').select(); toast('请手动复制所选文字'); }
};
$('saveLive').onclick = async () => {
    if (!liveRecording || liveSession) return;
    const recording = liveRecording;
    const form = new FormData();
    const params = {model:models.stream.name,title:$('title').value.trim(),text:$('liveText').value.trim()};
    form.append('params', JSON.stringify(params));
    form.append('audio',recording,'live.pcm');
    $('saveLive').disabled = true;
    try {
        const job = await api('studio/live',{method:'POST',body:form});
        if (recording === liveRecording) liveRecording = null;
        selected = job.id;
        $('search').value = '';
        all('[data-filter]')[0].click();
        await refresh();
        showPane('detail');
        toast('已保存录音和文字');
    } catch (error) { toast(error.message); }
    finally { updateLiveControls(); }
};

const drafts = {ttm:{},tts:{},asr:{}};
const musicModel = () => models.ttm.find(m => m.name === $('model').value);
const isAce = () => musicModel()?.arch === 'ace-music-v1-flash';
function updateLength() {
    const ace = isAce();
    $('limit').textContent = ace ? '时长上限（秒）' : '最大 Token 数';
    $('length').max = ace ? 600 : 15000;
    $('length').min = ace ? .08 : 2;
    $('length').step = ace ? .04 : 1;
}
$('model').onchange = () => {
    if (mode !== 'ttm') return;
    const tokens = Number($('length').value) * (Number($('length').max) === 600 ? 25 : 1);
    updateLength();
    $('length').value = isAce() ? Math.round(tokens)/25 : Math.round(tokens);
};
function changeMode(next) {
    if (mode === next) return;
    if (mode === 'asr') {
        finishLive();
        stopRecording();
        $('preview').pause();
    }
    if (mode) drafts[mode] = {model:$('model').value,title:$('title').value,seed:$('seed').value,
        steps:$('steps').value,normalize:$('normalize').checked};
    mode = next;
    const draft = drafts[mode], music = mode === 'ttm';
    const recognition = mode === 'asr';
    const options = music ? models.ttm : [models[mode]].filter(Boolean);
    all('[data-mode]').forEach(el => el.classList.toggle('active', el.dataset.mode === mode));
    $('music').hidden = !music;
    $('length').disabled = !music;
    $('speech').hidden = mode !== 'tts';
    $('recognition').hidden = !recognition;
    $('edit').querySelector('details').hidden = recognition;
    $('seed').disabled = recognition;
    $('asrModes').hidden = !recognition;
    $('live').hidden = true;
    $('generate').classList.remove('listening');
    if (recognition) updateSource();
    $('model').replaceChildren(...options.map(m => new Option(pretty(m.name),m.name)));
    if (options.some(m => m.name === draft.model)) $('model').value = draft.model;
    $('title').value = draft.title || '';
    $('seed').value = draft.seed ?? 42;
    $('normalize').checked = draft.normalize ?? true;
    const arch = models.tts?.arch.toLowerCase() || '';
    $('steps').value = draft.steps ?? (music ? 16 : arch === 'voxcpm2' ? 8 : 32);
    $('stepsField').hidden = !music && !/omnivoice|voxcpm2/.test(arch);
    $('steps').disabled = recognition || $('stepsField').hidden;
    $('voiceField').hidden = arch === 'kokoro';
    $('referenceField').hidden = !arch.startsWith('omnivoice');
    $('packField').hidden = arch !== 'kokoro';
    $('pack').value = models.tts?.pack || '未配置音色包';
    if (music) updateLength();
    $('edit').querySelector('.scroll').scrollTop = 0;
    const needPack = mode === 'tts' && arch === 'kokoro' && !models.tts?.pack;
    $('warning').textContent = needPack ? '请用 --tts-voice 指定 Kokoro 音色包' :
        '请启动服务时配置 --' + mode + '-model';
    $('warning').hidden = !!options.length && !needPack;
    $('generate').disabled = !$('warning').hidden;
    $('generate').innerHTML = recognition ? icon('transcript') + '开始转录' : icon(music ? 'sparkle' : 'mic') + (music ? '生成音乐' : '合成语音');
    if (recognition) setRecognition(streaming);
}
all('[data-mode]').forEach(el => el.onclick = () => changeMode(el.dataset.mode));
$('instrumental').onchange = () => $('words').hidden = $('instrumental').checked;
$('dice').onclick = () => $('seed').value = crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
all('[data-tag]').forEach(b => b.onclick = () => {
    const box = $('lyrics');
    const prefix = box.selectionStart && box.value[box.selectionStart-1] !== '\n' ? '\n' : '';
    box.setRangeText(prefix + '[' + b.dataset.tag + ']\n', box.selectionStart, box.selectionEnd, 'end');
    box.focus();
});
const presets = [
    ['华语民谣','温暖的华语流行民谣，清澈的女声，指弹木吉他，轻柔的弦乐'],
    ['午夜爵士','舒缓的爵士钢琴，低音提琴，轻柔的鼓刷，安静的小酒馆氛围'],
    ['复古电子','复古合成器，弹性低音，八十年代鼓机，霓虹夜色'],
    ['电影配乐','管弦乐与钢琴缓慢展开，大提琴独奏，逐渐升起的弦乐群'],
    ['独立摇滚','明亮的电吉他，饱满的贝斯，富有力量的鼓点，青春感男声'],
    ['东方意境','古筝与竹笛交织，柔和的环境音，舒缓悠长的旋律']
];
for (const [name, style] of presets) {
    const button = document.createElement('button');
    button.innerHTML = '<b>' + name + '</b>' + style;
    button.onclick = () => {
        $('style').value = style;
        $('picker').close();
    };
    $('presets').append(button);
}
$('templates').onclick = () => $('picker').showModal();
$('close').onclick = () => $('picker').close();

function reuse(p) {
    if (!['tts','ttm'].includes(p?.type)) return toast('参数文件缺少任务类型');
    changeMode(p.type);
    const found = [...$('model').options].some(opt => opt.value === p.model);
    if (found) $('model').value = p.model;
    $('seed').value = p.seed ?? 42;
    $('title').value = p.title || '';
    $('normalize').checked = p.normalize ?? true;
    if (mode === 'ttm') {
        $('style').value = p.style || '';
        $('lyrics').value = p.lyrics || '';
        $('instrumental').checked = !p.lyrics;
        $('instrumental').onchange();
        $('steps').value = p.ode_steps || 16;
        updateLength();
        $('length').value = (p.max_tokens || 750) / (isAce() ? 25 : 1);
    } else {
        $('ref').value = '';
        $('refText').value = p.ref_text || '';
        $('voice').value = p.voice || '';
        $('input').value = p.input || '';
        $('steps').value = p.n_steps || 32;
        if ([...$('language').options].some(o => o.value === p.language)) $('language').value = p.language;
    }
    showPane('edit');
    $('edit').querySelector('.scroll').scrollTop = 0;
    toast(p.reference ? '请重新选择参考音频' : found ? '已填入生成参数' : '原模型不可用，请检查模型选择');
}
$('import').onclick = () => $('json').click();
$('json').onchange = async () => {
    try {
        const data = JSON.parse(await $('json').files[0].text());
        reuse(data.params || data);
    } catch { toast('无法读取参数文件'); }
    $('json').value = '';
};

// Resample locally. The service receives only signed mono PCM, never a local path.
async function audioRequest(params, file, asr = false) {
    if (file.size > (asr ? 192 : 32)*1024*1024) throw Error('音频文件过大');
    const ctx = new OfflineAudioContext(1,1,asr ? params.rate : 24000);
    const audio = await ctx.decodeAudioData(await file.arrayBuffer());
    if (asr && audio.duration > 1800) throw Error('转录音频最长 30 分钟');
    if (!asr && (audio.duration < 1 || audio.duration > 30)) throw Error('参考音频应为 1–30 秒');
    const pcm = new Int16Array(audio.length);
    const channels = Array.from({length:audio.numberOfChannels},(_,i) => audio.getChannelData(i));
    for (let i = 0; i < audio.length; i++) {
        const x = channels.reduce((sum, ch) => sum + ch[i], 0) / channels.length;
        pcm[i] = Math.round(Math.max(-1,Math.min(1,x)) * 32767);
    }
    const form = new FormData();
    form.append('params', JSON.stringify(params));
    form.append(asr ? 'audio' : 'reference', new Blob([pcm]), 'voice.pcm');
    return {method:'POST',body:form};
}

$('edit').onsubmit = async event => {
    event.preventDefault();
    if (mode === 'asr' && streaming) return liveSession ? finishLive() : startLive();
    const p = {title:$('title').value.trim(),model:$('model').value,seed:Number($('seed').value),normalize:$('normalize').checked};
    const type = mode;
    if (type === 'ttm') {
        p.style = $('style').value.trim();
        p.lyrics = $('instrumental').checked ? '' : $('lyrics').value.trim();
        if (!p.style && !p.lyrics) return toast('请填写音乐描述或歌词');
        p.max_tokens = Math.round(Number($('length').value) * (isAce() ? 25 : 1));
        p.ode_steps = Number($('steps').value);
    } else if (type === 'tts') {
        p.input = $('input').value.trim();
        if (!p.input) return toast('请填写朗读文本');
        p.language = $('language').value;
        p.voice = $('voiceField').hidden ? '' : $('voice').value;
        p.n_steps = Number($('steps').value);
        p.ref_text = $('refText').value;
    }
    $('generate').disabled = true;
    try {
        const file = type === 'tts' && !$('referenceField').hidden && $('ref').files[0];
        const request = type === 'asr' ? await transcriptionRequest(p) : file ? await audioRequest(p,file) :
            {method:'POST',body:JSON.stringify(p),headers:{'Content-Type':'application/json'}};
        const job = await api(type === 'asr' ? 'asr/transcribe' : type + '/generate',request);
        selected = job.id;
        $('search').value = '';
        all('[data-filter]')[0].click();
        showPane('library');
        toast('已加入任务队列');
        await refresh();
    } catch (e) { toast(e.message); }
    finally { $('generate').disabled = !$('warning').hidden; }
};

async function refresh() {
    clearTimeout(pollTimer);
    const token = ++version;
    let delay = 8000;
    try {
        const data = await api('studio/library');
        if (token !== version) return;
        const previous = find(selected);
        const changed = JSON.stringify(jobs) !== JSON.stringify(data);
        jobs = data;
        const pending = jobs.filter(j => ['running','queued','cancelling','saving'].includes(j.status));
        if (pending.length) delay = 1100;
        $('server').classList.add('online');
        $('server').textContent = pending.length ? pending.length + ' 个任务处理中' : '本地服务在线';
        if (!find(selected)) selected = jobs[0]?.id || '';
        const current = find(selected);
        if ((!playing || (ready(current) && !ready(previous) && player.paused))) setTrack(ready(current) ? current : jobs.find(ready));
        for (const id of ['play','next','prev','seek','now']) $(id).disabled = !playing;
        if (changed || !jobs.length) {
            sources();
            renderList();
            if (!current || JSON.stringify(previous) !== JSON.stringify(current)) renderDetail();
        }
    } catch (e) {
        $('server').classList.remove('online');
        $('server').textContent = '连接中断，正在重试';
        console.error(e);
    } finally {
        if (token === version) pollTimer = setTimeout(refresh,delay);
    }
}

async function start() {
    setTheme(localStorage.getItem('studio.theme') === 'light');
    try {
        models = await api('studio/models');
        const lang = models.tts?.arch === 'kokoro' ? {Chinese:'中文',ipa:'IPA 音标'} :
            {Chinese:'中文',English:'英语',Japanese:'日语',Korean:'韩语',French:'法语',German:'德语',Spanish:'西班牙语'};
        for (const key of Object.keys(lang)) $('language').add(new Option(lang[key],key));
        streaming = !!models.stream && !models.asr;
        changeMode(models.ttm.length ? 'ttm' : models.tts ? 'tts' : (models.asr || models.stream) ? 'asr' : 'ttm');
        await refresh();
    } catch (e) {
        $('server').textContent = '连接失败';
        toast(e.message);
        setTimeout(start,5000);
    }
}
start();
