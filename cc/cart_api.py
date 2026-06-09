"""
장바구니 REST API + 웹 UI  (Express Checkout v3)
실행: python cart_api.py
브라우저: http://localhost:5000

[v3 추가 엔드포인트]
  POST /cart/remove           — 아이템 1개 제거 (내려놓기)
  POST /cart/clear/<pid>      — 특정 고객 카트 초기화 (타임아웃)
  POST /picking/update        — 실시간 집기 상태 수신 (카메라→서버)
  GET  /picking               — 현재 집기 상태 조회 (UI polling)
"""

from flask import Flask, jsonify, request, render_template_string
from datetime import datetime

app = Flask(__name__)

# ── 상태 저장소 ─────────────────────────────────
carts: dict[str, list] = {}          # { person_id: [{name, price}, ...] }
receipts: list[dict]   = []          # 결제 영수증 히스토리
connected_customers    = set()        # QR 스캔한 고객
picking_state: dict    = {}           # 실시간 집기 상태 {pid: {item, stage, progress, total}}

# ── HTML 템플릿 (관리자 대시보드) ────────────────
HTML = """
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Express Checkout — 장바구니</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0f0f1a;
    color: #eee;
    font-family: 'Segoe UI', Apple SD Gothic Neo, sans-serif;
    min-height: 100vh;
  }
  .layout {
    display: flex;
    gap: 20px;
    max-width: 960px;
    margin: 40px auto;
    padding: 0 16px;
    align-items: flex-start;
  }
  .panel { flex: 1; }
  .panel-right { width: 280px; flex-shrink: 0; }
  .card {
    background: #1a1a2e;
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
  }
  .card-title {
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #666;
    margin-bottom: 12px;
  }
  h1 { font-size: 1.4rem; color: #ff4d6d; margin-bottom: 20px; }

  .customer-block { margin-bottom: 14px; }
  .customer-header { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }
  .customer-dot { width: 10px; height: 10px; border-radius: 50%; }
  .customer-label { font-size: 0.9rem; font-weight: 600; }

  .item {
    background: #12122a;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .item-name { font-size: 0.9rem; }
  .item-qty {
    background: #2a2a4a; color: #aaa;
    border-radius: 12px; padding: 1px 8px;
    font-size: 0.75rem; margin-left: 6px;
  }
  .item-price { color: #ff4d6d; font-size: 0.85rem; font-weight: 600; }
  .customer-total { text-align: right; color: #888; font-size: 0.8rem; margin-top: 4px; }
  .customer-total span { color: #ff8fa3; font-weight: 600; }

  .checkout-btn {
    width: 100%; margin-top: 8px; padding: 8px;
    background: transparent; border: 1px solid #ff4d6d44;
    color: #ff4d6d; border-radius: 8px; font-size: 0.8rem;
    cursor: pointer; transition: background 0.2s;
  }
  .checkout-btn:hover { background: #ff4d6d22; }

  .empty { color: #444; text-align: center; padding: 40px 0; font-size: 0.9rem; }

  .summary-row {
    display: flex; justify-content: space-between;
    font-size: 0.9rem; padding: 5px 0;
    border-bottom: 1px solid #2a2a3e;
  }
  .summary-row:last-child { border-bottom: none; }
  .summary-row .val { color: #ff4d6d; font-weight: 600; }
  .grand-total {
    margin-top: 14px; padding: 12px 0 0;
    border-top: 1px solid #2a2a3e;
    display: flex; justify-content: space-between;
    font-size: 1.1rem; font-weight: 700; color: #ff4d6d;
  }
  .clear-btn {
    display: block; width: 100%; margin-top: 14px; padding: 11px;
    background: #ff4d6d; color: white; border: none;
    border-radius: 10px; font-size: 0.9rem; cursor: pointer;
  }
  .clear-btn:hover { background: #e63559; }

  /* 영수증 */
  .receipt {
    background: #12122a; border-radius: 8px;
    padding: 10px 12px; margin-bottom: 8px; font-size: 0.8rem;
  }
  .receipt-time { color: #555; margin-bottom: 4px; }
  .receipt-line { display: flex; justify-content: space-between; color: #888; }
  .receipt-line .amt { color: #ff8fa3; }

  /* 집기 상태 패널 */
  .pick-row {
    display: flex; align-items: center; gap: 8px;
    padding: 6px 0; font-size: 0.8rem;
    border-bottom: 1px solid #1e1e3a;
  }
  .pick-badge {
    padding: 2px 8px; border-radius: 10px;
    font-size: 0.7rem; font-weight: 700;
  }
  .badge-picking  { background: #1a4a2a; color: #4cff90; }
  .badge-holding  { background: #1a2a4a; color: #4c90ff; }
  .badge-releasing{ background: #3a2a1a; color: #ffa04c; }
  .pick-bar-wrap { flex: 1; background: #1a1a2a; border-radius: 4px; height: 6px; }
  .pick-bar { height: 6px; border-radius: 4px; transition: width 0.3s; }

  .badge {
    position: fixed; top: 16px; right: 16px;
    background: #ff4d6d; color: white;
    padding: 8px 18px; border-radius: 20px;
    font-size: 0.85rem; opacity: 0;
    transition: opacity 0.3s; pointer-events: none; z-index: 999;
  }

  .c0{color:#ff6b6b}.dot0{background:#ff6b6b}
  .c1{color:#4ecdc4}.dot1{background:#4ecdc4}
  .c2{color:#95e06c}.dot2{background:#95e06c}
  .c3{color:#ffd93d}.dot3{background:#ffd93d}
  .c4{color:#c77dff}.dot4{background:#c77dff}
  .c5{color:#ff9f43}.dot5{background:#ff9f43}
</style>
</head>
<body>
<div class="layout">
  <div class="panel">
    <h1>🛒 Express Checkout v3</h1>

    <!-- 실시간 집기 상태 -->
    <div class="card" id="pick-card" style="display:none">
      <div class="card-title">🤚 실시간 집기 상태</div>
      <div id="pick-container"></div>
    </div>

    <div id="carts-container">
      <p class="empty">카메라 앞에 상품을 들어보세요</p>
    </div>
  </div>

  <div class="panel-right">
    <div class="card">
      <div class="card-title">전체 요약</div>
      <div id="summary-container">
        <p class="empty" style="padding:20px 0">-</p>
      </div>
    </div>
    <div class="card">
      <div class="card-title">결제 완료 내역</div>
      <div id="receipts-container">
        <p class="empty" style="padding:16px 0;font-size:0.8rem">없음</p>
      </div>
    </div>
  </div>
</div>
<div class="badge" id="badge"></div>

<script>
  const COLORS = ['c0','c1','c2','c3','c4','c5'];
  const DOTS   = ['dot0','dot1','dot2','dot3','dot4','dot5'];
  const BAR_COLORS = {picking:'#4cff90', holding:'#4c90ff', releasing:'#ffa04c'};
  let prevTotal = 0, pidColorMap = {}, pidIndex = 0;

  function getColor(pid) {
    if (!(pid in pidColorMap)) { pidColorMap[pid] = pidIndex++ % COLORS.length; }
    return pidColorMap[pid];
  }
  function fmt(n) { return Number(n).toLocaleString() + '원'; }
  function setHTML(el, html) { if (el.innerHTML !== html) el.innerHTML = html; }

  async function fetchAll() {
    const [cartRes, recRes, pickRes] = await Promise.all([
      fetch('/cart'), fetch('/receipts'), fetch('/picking')
    ]);
    const data     = await cartRes.json();
    const receipts = await recRes.json();
    const picks    = await pickRes.json();
    renderPicking(picks);
    renderCarts(data);
    renderSummary(data);
    renderReceipts(receipts);
  }

  function renderPicking(picks) {
    const card = document.getElementById('pick-card');
    const cont = document.getElementById('pick-container');
    const pids = Object.keys(picks);
    if (pids.length === 0) { card.style.display = 'none'; return; }
    card.style.display = 'block';
    let html = '';
    pids.forEach(pid => {
      const p = picks[pid];
      const ratio = Math.min(p.progress / Math.max(p.total, 1) * 100, 100);
      const bc = BAR_COLORS[p.stage] || '#aaa';
      const badge = `badge-${p.stage}`;
      html += `<div class="pick-row">
        <span class="${COLORS[getColor(pid)]}">ID:${pid}</span>
        <span class="pick-badge ${badge}">${p.stage.toUpperCase()}</span>
        <span style="color:#aaa;min-width:70px">${p.item}</span>
        <div class="pick-bar-wrap">
          <div class="pick-bar" style="width:${ratio}%;background:${bc}"></div>
        </div>
        <span style="color:#666;font-size:0.7rem">${p.progress}/${p.total}</span>
      </div>`;
    });
    setHTML(cont, html);
  }

  function renderCarts(data) {
    const container = document.getElementById('carts-container');
    const pids = Object.keys(data).filter(p => data[p].length > 0);
    if (pids.length === 0) {
      setHTML(container, '<p class="empty">카메라 앞에 상품을 들어보세요</p>');
      prevTotal = 0; return;
    }
    let totalNow = 0, html = '';
    pids.forEach(pid => {
      const items = data[pid];
      const ci = getColor(pid);
      const counts = {};
      let subtotal = 0;
      items.forEach(item => {
        counts[item.name] = counts[item.name] || { qty: 0, price: item.price };
        counts[item.name].qty++;
        subtotal += item.price;
      });
      totalNow += subtotal;
      const itemsHTML = Object.entries(counts).map(([name, {qty, price}]) => `
        <div class="item">
          <span class="item-name">${name}<span class="item-qty">x${qty}</span></span>
          <span class="item-price">${fmt(price * qty)}</span>
        </div>`).join('');
      html += `<div class="customer-block">
        <div class="customer-header">
          <div class="customer-dot ${DOTS[ci]}"></div>
          <span class="customer-label ${COLORS[ci]}">고객 ID: ${pid}</span>
        </div>
        ${itemsHTML}
        <div class="customer-total">소계: <span>${fmt(subtotal)}</span></div>
        <button class="checkout-btn" onclick="checkout('${pid}')">✓ ID:${pid} 결제 완료</button>
      </div>`;
    });
    setHTML(container, html);
    if (totalNow > prevTotal) showBadge('🛒 상품이 추가되었습니다!');
    else if (totalNow < prevTotal) showBadge('↩️ 상품이 제거되었습니다');
    prevTotal = totalNow;
  }

  function renderSummary(data) {
    const container = document.getElementById('summary-container');
    const pids = Object.keys(data).filter(p => data[p].length > 0);
    if (pids.length === 0) {
      setHTML(container, '<p class="empty" style="padding:20px 0">-</p>'); return;
    }
    let grand = 0, html = '';
    pids.forEach(pid => {
      const sub = data[pid].reduce((s, i) => s + i.price, 0);
      grand += sub;
      html += `<div class="summary-row">
        <span>고객 ${pid} (${data[pid].length}개)</span>
        <span class="val">${fmt(sub)}</span>
      </div>`;
    });
    html += `<div class="grand-total"><span>합계</span><span>${fmt(grand)}</span></div>`;
    html += `<button class="clear-btn" onclick="clearAll()">전체 초기화</button>`;
    setHTML(container, html);
  }

  function renderReceipts(receipts) {
    const container = document.getElementById('receipts-container');
    if (receipts.length === 0) {
      setHTML(container,'<p class="empty" style="padding:16px 0;font-size:0.8rem">없음</p>');
      return;
    }
    const html = receipts.slice(-5).reverse().map(r => `
      <div class="receipt">
        <div class="receipt-time">${r.time} · 고객 ${r.person_id}${r.auto ? ' ⚡자동결제' : ''}</div>
        ${r.items.map(i=>`<div class="receipt-line"><span>${i.name}</span><span class="amt">${fmt(i.price)}</span></div>`).join('')}
        <div class="receipt-line" style="margin-top:4px;font-weight:600">
          <span>합계</span><span class="amt">${fmt(r.total)}</span>
        </div>
      </div>`).join('');
    setHTML(container, html);
  }

  async function checkout(pid) {
    await fetch(`/cart/checkout/${pid}`, { method: 'POST' });
    showBadge(`✅ 고객 ${pid} 결제 완료!`);
    fetchAll();
  }
  async function clearAll() {
    await fetch('/cart/clear', { method: 'DELETE' });
    pidColorMap = {}; pidIndex = 0; fetchAll();
  }
  function showBadge(msg) {
    const b = document.getElementById('badge');
    b.textContent = msg; b.style.opacity = '1';
    clearTimeout(b._t);
    b._t = setTimeout(() => b.style.opacity = '0', 2200);
  }

  fetchAll();
  setInterval(fetchAll, 800);
</script>
</body>
</html>
"""

# ── 고객 개인 영수증 페이지 (QR 스캔 후 스마트폰에서 보는 화면) ──
CART_HTML = """
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>내 장바구니</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #f5f5f0;
    font-family: 'Courier New', Courier, monospace;
    display: flex; justify-content: center;
    padding: 40px 16px; min-height: 100vh;
  }
  .receipt {
    background: white; width: 100%; max-width: 340px;
    padding: 32px 24px; box-shadow: 0 2px 20px rgba(0,0,0,0.1); border-radius: 4px;
  }
  .store-name { text-align: center; font-size: 1.2rem; font-weight: 700; letter-spacing: 0.15em; margin-bottom: 4px; }
  .store-sub { text-align: center; font-size: 0.7rem; color: #999; margin-bottom: 20px; letter-spacing: 0.1em; }
  .divider { border: none; border-top: 1px dashed #ccc; margin: 14px 0; }
  .meta { font-size: 0.72rem; color: #888; display: flex; justify-content: space-between; margin-bottom: 4px; }
  .item-row {
    display: flex; justify-content: space-between; align-items: flex-start;
    padding: 8px 0; border-bottom: 1px dotted #eee; font-size: 0.85rem;
  }
  .item-row:last-child { border-bottom: none; }
  .item-left { flex: 1; }
  .item-name { font-weight: 600; margin-bottom: 2px; }
  .item-unit { font-size: 0.72rem; color: #aaa; }
  .item-amount { font-weight: 700; color: #222; white-space: nowrap; }
  .total-section { margin-top: 16px; padding-top: 12px; border-top: 2px solid #222; }
  .total-row { display: flex; justify-content: space-between; font-size: 1.1rem; font-weight: 700; }
  .total-amount { color: #e63559; }
  .item-count { font-size: 0.72rem; color: #aaa; text-align: right; margin-top: 4px; }
  .empty { text-align: center; color: #bbb; padding: 40px 0; font-size: 0.85rem; }
  .footer { text-align: center; font-size: 0.65rem; color: #ccc; margin-top: 8px; }

  /* 실시간 집기 상태 바 */
  .pick-status {
    background: #f0fff4; border: 1px solid #c6f6d5;
    border-radius: 8px; padding: 10px 12px; margin-bottom: 14px;
    font-size: 0.78rem;
  }
  .pick-status-title { color: #276749; font-weight: 700; margin-bottom: 6px; }
  .pick-bar-wrap { background: #e2e8f0; border-radius: 4px; height: 8px; margin-top: 4px; }
  .pick-bar { height: 8px; border-radius: 4px; background: #38a169; transition: width 0.3s; }
  .pick-none { color: #999; font-size: 0.78rem; text-align: center; }

  .live-dot {
    display: inline-block; width: 6px; height: 6px;
    background: #4caf50; border-radius: 50%; margin-right: 4px;
    animation: blink 1.2s infinite;
  }
  @keyframes blink { 0%,100%{opacity:1}50%{opacity:0.2} }
</style>
</head>
<body>
<div class="receipt">
  <div class="store-name">EXPRESS CHECKOUT</div>
  <div class="store-sub"><span class="live-dot"></span>LIVE · 고객 번호 {{ person_id }}</div>
  <hr class="divider">
  <div class="meta">
    <span id="datetime">--:--:--</span>
    <span>CUSTOMER #{{ person_id }}</span>
  </div>
  <hr class="divider">

  <!-- 집기 상태 -->
  <div id="pick-status-area"></div>

  <div id="items"><p class="empty">상품을 집어보세요!</p></div>
  <div id="total-section"></div>
  <p class="footer">* 실시간 자동 업데이트 *</p>
</div>

<script>
  const pid = "{{ person_id }}";
  function fmt(n) { return Number(n).toLocaleString() + '원'; }
  function updateTime() {
    document.getElementById('datetime').textContent = new Date().toLocaleTimeString('ko-KR');
  }
  setInterval(updateTime, 1000); updateTime();

  async function refresh() {
    const [cartRes, pickRes] = await Promise.all([
      fetch('/cart'), fetch('/picking')
    ]);
    const data  = await cartRes.json();
    const picks = await pickRes.json();
    const items = data[pid] || [];
    const myPick = picks[pid];

    // 집기 상태
    const pArea = document.getElementById('pick-status-area');
    if (myPick && myPick.stage !== 'idle') {
      const ratio = Math.min(myPick.progress / Math.max(myPick.total,1) * 100, 100);
      const stageKr = {picking:'집는 중', holding:'들고 있음', releasing:'내려놓는 중'}[myPick.stage] || myPick.stage;
      pArea.innerHTML = `<div class="pick-status">
        <div class="pick-status-title">🤚 ${myPick.item} — ${stageKr}</div>
        <div class="pick-bar-wrap"><div class="pick-bar" style="width:${ratio}%"></div></div>
      </div>`;
    } else {
      pArea.innerHTML = '';
    }

    const itemsEl = document.getElementById('items');
    const totalEl = document.getElementById('total-section');
    if (items.length === 0) {
      itemsEl.innerHTML = '<p class="empty">상품을 집어보세요!</p>';
      totalEl.innerHTML = ''; return;
    }
    const counts = {}; let total = 0;
    items.forEach(item => {
      if (!counts[item.name]) counts[item.name] = { qty: 0, price: item.price };
      counts[item.name].qty++; total += item.price;
    });
    itemsEl.innerHTML = Object.entries(counts).map(([name,{qty,price}]) => `
      <div class="item-row">
        <div class="item-left">
          <div class="item-name">${name}</div>
          <div class="item-unit">${fmt(price)} × ${qty}개</div>
        </div>
        <div class="item-amount">${fmt(price * qty)}</div>
      </div>`).join('');
    totalEl.innerHTML = `<div class="total-section">
      <div class="total-row"><span>합 계</span><span class="total-amount">${fmt(total)}</span></div>
      <div class="item-count">총 ${items.length}개 상품</div>
    </div>`;
  }

  refresh();
  setInterval(refresh, 800);
</script>
</body>
</html>
"""


# ══════════════════════════════════════════════════════════════════
# API 엔드포인트
# ══════════════════════════════════════════════════════════════════

@app.get("/")
def index():
    return render_template_string(HTML)


# ── 카트 조회 ──────────────────────────────────────────────────
@app.get("/cart")
def get_cart():
    return jsonify(carts)


# ── 아이템 추가 ────────────────────────────────────────────────
@app.post("/cart/add")
def add_item():
    data      = request.get_json(force=True)
    name      = data.get("name", "unknown")
    price     = int(data.get("price", 1500))
    person_id = str(data.get("person_id", "0"))

    carts.setdefault(person_id, [])
    item = {"name": name, "price": price}
    carts[person_id].append(item)

    print(f"  [추가] 고객 {person_id} ← {name} ({price:,}원)  "
          f"소계: {sum(i['price'] for i in carts[person_id]):,}원")

    return jsonify({"ok": True, "person_id": person_id,
                    "item": item, "count": len(carts[person_id])})


# ── 아이템 제거 (내려놓기) — v3 신규 ──────────────────────────
@app.post("/cart/remove")
def remove_item():
    """
    body: { "name": str, "person_id": int|str }
    해당 고객 카트에서 name과 일치하는 첫 번째 항목을 제거
    """
    data      = request.get_json(force=True)
    name      = data.get("name", "")
    person_id = str(data.get("person_id", "0"))

    cart = carts.get(person_id, [])
    removed = False
    for i, item in enumerate(cart):
        if item["name"] == name:
            cart.pop(i)
            removed = True
            break

    if removed:
        print(f"  [제거] 고객 {person_id} → {name}  "
              f"잔여: {sum(i['price'] for i in cart):,}원")

    return jsonify({"ok": removed, "person_id": person_id,
                    "removed": name, "remaining": len(cart)})


# ── 특정 고객 결제 완료 ────────────────────────────────────────
@app.post("/cart/checkout/<person_id>")
def checkout(person_id: str):
    items = carts.get(person_id, [])
    if not items:
        return jsonify({"ok": False, "msg": "빈 카트"}), 400

    total = sum(i["price"] for i in items)
    # auto 플래그: 쿼리 파라미터 ?auto=1 로 자동결제 구분
    is_auto = request.args.get("auto", "0") == "1"
    receipt = {
        "time"     : datetime.now().strftime("%H:%M:%S"),
        "person_id": person_id,
        "items"    : list(items),
        "total"    : total,
        "auto"     : is_auto,
    }
    receipts.append(receipt)
    carts[person_id] = []

    label = "자동결제" if is_auto else "결제"
    print(f"  [{label}] 고객 {person_id}  {total:,}원  ({len(items)}개)")

    return jsonify({"ok": True, "receipt": receipt})


# ── 특정 고객 카트 강제 초기화 — v3 신규 ───────────────────────
@app.post("/cart/clear/<person_id>")
def clear_person_cart(person_id: str):
    """타임아웃 등으로 특정 고객 카트만 비우기 (영수증 저장 안 함)"""
    before = len(carts.get(person_id, []))
    carts[person_id] = []
    print(f"  [초기화] 고객 {person_id} 카트 ({before}개 제거)")
    return jsonify({"ok": True, "person_id": person_id, "removed": before})


# ── 전체 초기화 ────────────────────────────────────────────────
@app.delete("/cart/clear")
def clear_all():
    carts.clear()
    receipts.clear()
    picking_state.clear()
    print("  [전체 초기화]")
    return jsonify({"ok": True})


# ── 영수증 조회 ────────────────────────────────────────────────
@app.get("/receipts")
def get_receipts():
    return jsonify(receipts)


# ── QR 스캔 / 고객 장바구니 페이지 ──────────────────────────────
@app.get("/cart/<person_id>")
def cart_page(person_id: str):
    connected_customers.add(person_id)
    return render_template_string(CART_HTML, person_id=person_id)


# ── QR 스캔 여부 확인 ──────────────────────────────────────────
@app.get("/connected/<person_id>")
def is_connected(person_id: str):
    return jsonify({"connected": person_id in connected_customers})


# ── 실시간 집기 상태 수신 — v3 신규 ──────────────────────────────
@app.post("/picking/update")
def update_picking():
    """
    body: { "pid": {"item": str, "stage": str, "progress": int, "total": int}, ... }
    """
    data = request.get_json(force=True) or {}
    picking_state.clear()
    picking_state.update(data)
    return jsonify({"ok": True})


# ── 실시간 집기 상태 조회 — v3 신규 ──────────────────────────────
@app.get("/picking")
def get_picking():
    return jsonify(picking_state)


# ══════════════════════════════════════════════════════════════════
# 실행
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 50)
    print("  Express Checkout v3 — API 서버")
    print("  관리자 UI : http://localhost:5000")
    print("  고객 UI   : http://localhost:5000/cart/<id>")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=False)
