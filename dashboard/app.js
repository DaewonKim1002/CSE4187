/* Final Strategy dashboard. Reads window.DASHBOARD_DATA (data.js) and renders
   every section. Display only: values are formatted, never recomputed, except
   simple ratios that are labelled as such (shares of a bar, budget use). */
(function () {
  'use strict';
  var D = window.DASHBOARD_DATA;
  var $ = function (id) { return document.getElementById(id); };
  var DASH = '—';

  if (!D) {
    document.querySelector('main').innerHTML =
      '<section class="hero"><h1>데이터가 없습니다</h1><p class="lead">저장소 루트에서 ' +
      '<code>python dashboard/build_data.py</code>를 실행해 <code>data.js</code>를 만든 뒤 새로 고치세요.</p></section>';
    return;
  }

  /* ---------- formatting ---------- */
  // Empty CSV cells, null and missing fields mean "not available", never zero.
  function num(v) {
    if (v === null || v === undefined || v === '') return null;
    var n = Number(v);
    return isFinite(n) ? n : null;
  }
  function fmt(v, digits) {
    var n = num(v);
    if (n === null) return DASH;
    digits = digits || 0;
    return n.toLocaleString('ko-KR', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }
  function pct(v, digits) {
    var n = num(v);
    return n === null ? DASH : fmt(n * 100, digits === undefined ? 1 : digits) + '%';
  }
  function bool(v) { return v === true || v === 'True'; }
  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }
  function short(hash) { return hash ? String(hash).slice(0, 12) + '…' : DASH; }
  function tip(text) { return ' data-tip="' + esc(text) + '"'; }
  function table(el, head, rows) {
    el.innerHTML =
      '<thead><tr>' + head.map(function (h) {
        return '<th' + (h.num ? ' class="num"' : '') + '>' + esc(h.label) + '</th>';
      }).join('') + '</tr></thead><tbody>' +
      rows.map(function (r) {
        return '<tr' + (r.cls ? ' class="' + r.cls + '"' : '') + (r.attrs || '') + '>' +
          r.cells.map(function (c, i) {
            return '<td' + (head[i].num ? ' class="num"' : '') + '>' + c + '</td>';
          }).join('') + '</tr>';
      }).join('') + '</tbody>';
  }
  function kv(el, pairs) {
    el.innerHTML = pairs.map(function (p) {
      return '<dt>' + esc(p[0]) + '</dt><dd>' + p[1] + '</dd>';
    }).join('');
  }
  function hbar(el, rows, maxValue) {
    var max = maxValue || Math.max.apply(null, rows.map(function (r) { return r.value || 0; }));
    el.innerHTML = rows.map(function (r) {
      var w = r.value === null ? 0 : (r.value / max) * 100;
      return '<div class="hbar-row"' + tip(r.tip) + '>' +
        '<div class="hbar-label">' + esc(r.label) + (r.sub ? '<span class="cell-sub">' + esc(r.sub) + '</span>' : '') + '</div>' +
        '<div class="hbar-track">' + (r.value === null ? '' :
          '<div class="hbar-fill' + (r.hl ? ' hl' : '') + '" style="width:' + w + '%"></div>') + '</div>' +
        '<div class="hbar-val' + (r.value === null ? ' muted' : '') + '">' + r.text + '</div></div>';
    }).join('');
  }

  var B = D.budget_summary;
  var UNIT = '원천 금액 단위 (currency ' + B.currency + ', amount_unit ' + B.amount_unit + ')';

  /* ---------- hero & nav ---------- */
  function statusPills() {
    var out = [];
    out.push(B.accepted_for_planning
      ? '<span class="pill green">계획 승인</span>'
      : '<span class="pill warn">계획 보류</span>');
    if (!B.dispatch_authorized) out.push('<span class="pill">조회 전용 · 발송 미승인</span>');
    return out.join('');
  }
  $('nav-status').innerHTML = statusPills();
  $('hero-pills').innerHTML = statusPills() +
    '<span class="pill">정책 ' + esc(B.policy_id) + ' · ' + esc(B.policy_version) + '</span>' +
    '<span class="pill">기준 시각 ' + esc(B.as_of_at.slice(0, 10)) + ' UTC</span>';
  $('hero-lead').textContent =
    '고객 ' + fmt(B.population_count) + '명 중 ' + fmt(B.send_count) + '명에게 쿠폰을 보내는 계획입니다. ' +
    '예상 비용 ' + fmt(B.expected_cost) + '으로 4주 예상 순가치 ' + fmt(B.expected_net_value) +
    '을 기대합니다. 금액은 통화가 지정되지 않은 원천 단위입니다.';

  /* ---------- budget & what-if ---------- */
  var scenarios = D.what_if;
  var current = 'budget_100';
  function scenarioLabel(s) { return fmt(num(s.budget_ratio) * 100) + '%'; }
  function accepted(s) { return bool(s.accepted_for_planning); }

  function renderScenario() {
    var s = scenarios.filter(function (x) { return x.scenario_id === current; })[0] || scenarios[0];
    var ok = accepted(s);
    var na = function (text) { return ok ? text : DASH; };
    var roiOk = ok && num(s.send_count) > 0 && num(s.expected_roi) !== null;

    $('scenario-switch').innerHTML = scenarios.map(function (x) {
      return '<button type="button" data-scenario="' + x.scenario_id + '" aria-pressed="' +
        (x.scenario_id === s.scenario_id) + '">예산 ' + scenarioLabel(x) + '</button>';
    }).join('');

    $('budget-tiles').innerHTML = [
      { label: '예상 순가치 (4주)', value: na(fmt(s.expected_net_value)), note: '증분 매출 ' + na(fmt(s.expected_incremental_revenue)) + ' − 예상 비용', dark: true },
      { label: '발송 대상', value: na(fmt(s.send_count) + '명'), note: ok ? '채점 고객 ' + fmt(B.population_count) + '명 중 ' + pct(num(s.send_count) / B.population_count) : '계획 보류 · 산출 불가' },
      { label: '예상 비용', value: na(fmt(s.expected_cost)), note: '계획 한도 ' + fmt(s.planning_budget) + ' · 잔액 ' + na(fmt(s.remaining_planning_budget, 2)) },
      { label: '예상 ROI (대리지표)', value: roiOk ? fmt(s.expected_roi, 2) + '배' : DASH, note: roiOk ? '예상 순가치 ÷ 예상 비용. 실현 ROI 아님' : '산출 불가' }
    ].map(function (t) {
      return '<div class="tile' + (t.dark ? ' dark' : '') + '"><div class="tile-label">' + t.label +
        '</div><div class="tile-value">' + t.value + '</div><div class="tile-note">' + t.note + '</div></div>';
    }).join('');

    // Stacked bar: official budget = send cost + discount cost + unused planning budget + reserve.
    var official = num(s.official_budget);
    var parts = [
      { cls: 'sw-send', label: '발송비', value: ok ? num(s.expected_send_cost) : null },
      { cls: 'sw-discount', label: '예상 할인액', value: ok ? num(s.expected_discount_cost) : null },
      { cls: 'sw-remain', label: '계획 한도 잔액', value: ok ? num(s.remaining_planning_budget) : num(s.planning_budget) },
      { cls: 'sw-reserve', label: '예비비 ' + s.reserve_percentage + '%', value: num(s.reserved_amount) }
    ];
    $('flow-sub').textContent = '공식 예산 ' + fmt(s.official_budget) + ' · ' + UNIT;
    $('budget-flow').innerHTML =
      '<div class="flow">' + parts.filter(function (p) { return p.value !== null; }).map(function (p) {
        return '<div class="flow-seg ' + p.cls + '" style="flex:' + p.value + ' 0 0"' +
          tip(p.label + '\n' + fmt(p.value, 2) + ' · 공식 예산의 ' + pct(p.value / official)) + '></div>';
      }).join('') + '</div><div class="legend">' + parts.map(function (p) {
        return '<div class="legend-item"><span class="legend-sw ' + p.cls + '"></span><span>' + esc(p.label) +
          '</span><b>' + (p.value === null ? DASH : fmt(p.value, p.value < 100 ? 2 : 0)) + '</b></div>';
      }).join('') + '</div>';

    kv($('solver-kv'), [
      ['계획 승인', ok ? '<span class="pill green">승인</span>' : '<span class="pill warn">보류</span>'],
      ['Solver 상태', '<span class="mono">' + esc(s.status) + '</span>'],
      ['최적성 Gap', fmt(s.optimality_gap, 4)],
      ['알고리즘', esc(B.algorithm.toUpperCase()) + ' · ' + esc(B.algorithm_version)],
      ['Decimal 전역 최적성 증명', B.decimal_optimality_proven ? '예' : '아니오 (별도 벤치마크에서만 확인)'],
      ['Solver 시간', (D.validation.solver_time_seconds[s.scenario_id] !== undefined
        ? fmt(D.validation.solver_time_seconds[s.scenario_id], 1) + '초' : DASH)],
      ['결정 지문', '<span class="mono"' + tip(s.decision_fingerprint) + '>' + short(s.decision_fingerprint) + '</span>']
    ]);

    var metrics = [
      { key: 'send_count', title: '발송 대상 (명)', digits: 0 },
      { key: 'expected_net_value', title: '예상 순가치', digits: 0 },
      { key: 'expected_roi', title: '예상 ROI (배)', digits: 2 }
    ];
    $('whatif-charts').innerHTML = metrics.map(function (m) {
      var max = Math.max.apply(null, scenarios.map(function (x) { return accepted(x) ? num(x[m.key]) || 0 : 0; }));
      return '<div><div class="multi-title">' + m.title + '</div><div class="multi-plot">' +
        scenarios.map(function (x) {
          var v = accepted(x) ? num(x[m.key]) : null;
          return '<button type="button" class="mbar" data-scenario="' + x.scenario_id + '" aria-pressed="' +
            (x.scenario_id === s.scenario_id) + '"' +
            tip('예산 ' + scenarioLabel(x) + '\n' + m.title + ': ' + (v === null ? '산출 불가' : fmt(v, m.digits))) + '>' +
            '<span class="mbar-val">' + (v === null ? DASH : fmt(v, m.digits)) + '</span>' +
            '<span class="mbar-fill" style="height:' + (v === null || !max ? 0 : (v / max) * 78) + '%"></span></button>';
        }).join('') + '</div><div class="multi-axis">' +
        scenarios.map(function (x) { return '<span>' + scenarioLabel(x) + '</span>'; }).join('') + '</div></div>';
    }).join('');

    table($('whatif-table'), [
      { label: '시나리오' }, { label: '상태' }, { label: '공식 예산', num: 1 }, { label: '계획 한도', num: 1 },
      { label: '예상 비용', num: 1 }, { label: '발송', num: 1 }, { label: '예상 순가치', num: 1 },
      { label: 'ROI', num: 1 }, { label: '추가 비용 1단위당 순가치', num: 1 }
    ], scenarios.map(function (x) {
      var a = accepted(x);
      return {
        cls: x.scenario_id === s.scenario_id ? 'is-selected' : '',
        cells: [
          '예산 ' + scenarioLabel(x),
          a ? '<span class="pill green">승인</span>' : '<span class="pill warn">보류 · ' + esc(x.status) + '</span>',
          fmt(x.official_budget), fmt(x.planning_budget),
          a ? fmt(x.expected_cost) : DASH, a ? fmt(x.send_count) : DASH, a ? fmt(x.expected_net_value) : DASH,
          a && num(x.send_count) > 0 ? fmt(x.expected_roi, 2) : DASH,
          fmt(x.marginal_net_value_per_additional_expected_cost, 2)
        ]
      };
    }));
  }
  document.addEventListener('click', function (e) {
    var b = e.target.closest('[data-scenario]');
    if (!b) return;
    current = b.getAttribute('data-scenario');
    renderScenario();
  });
  renderScenario();

  /* ---------- segments ---------- */
  var BAND = {
    high: '높음', low: '낮음', positive: '양(+)', negative: '음(−)', neutral_low: '중립·낮음',
    high_value: '고가치', standard_value: '일반'
  };
  (function () {
    var rows = D.policy_segments.slice().sort(function (a, b) { return num(b.customer_count) - num(a.customer_count); });
    var max = num(rows[0].customer_count);
    var pop = rows[0].population_count;
    $('policy-sub').textContent = '분모: 채점 고객 ' + fmt(pop) + '명. 고객이 없는 세그먼트의 평균은 산출하지 않습니다. CLV는 52주 금액입니다.';
    table($('policy-table'), [
      { label: '이탈 위험' }, { label: 'Uplift' }, { label: 'CLV' }, { label: '고객 수' }, { label: '비율', num: 1 },
      { label: '평균 이탈 확률', num: 1 }, { label: '평균 Uplift', num: 1 }, { label: '평균 CLV', num: 1 }, { label: '평균 우선순위', num: 1 }
    ], rows.map(function (r) {
      var n = num(r.customer_count);
      return {
        cls: n ? '' : 'muted',
        attrs: tip(r.segment_name + '\n' + fmt(n) + '명 · ' + pct(r.customer_ratio, 2)),
        cells: [
          BAND[r.churn_band] || esc(r.churn_band), BAND[r.uplift_band] || esc(r.uplift_band), BAND[r.clv_band] || esc(r.clv_band),
          '<div class="inbar"><div class="inbar-track"><div class="inbar-fill" style="width:' + (n / max) * 100 +
            '%"></div></div><span class="inbar-val">' + fmt(n) + '</span></div>',
          pct(r.customer_ratio, 2), pct(r.mean_churn_probability),
          num(r.mean_uplift_score) === null ? DASH : fmt(num(r.mean_uplift_score) * 100, 2) + '%p',
          fmt(r.mean_predicted_clv_12m), fmt(r.mean_priority_score, 1)
        ]
      };
    }));

    var biz = D.business_segments.slice().sort(function (a, b) { return num(b.customers) - num(a.customers); });
    var bmax = num(biz[0].customers);
    var total = D.metadata.roster_count;
    $('business-sub').textContent = '분모: 모델 제외를 포함한 전체 명부 ' + fmt(total) + '명. 발송은 100% 기본 계획 기준입니다.';
    table($('business-table'), [
      { label: '세그먼트' }, { label: '고객 수' }, { label: '비율', num: 1 }, { label: '발송', num: 1 },
      { label: '세그먼트 내 발송률', num: 1 }, { label: '평균 이탈 확률', num: 1 }, { label: '평균 Uplift', num: 1 }, { label: '평균 CLV', num: 1 }
    ], biz.map(function (r) {
      var n = num(r.customers), sends = num(r.sends);
      return {
        cls: n ? '' : 'muted',
        cells: [
          '<span class="mono">' + esc(r.segment) + '</span>',
          '<div class="inbar"><div class="inbar-track"><div class="inbar-fill" style="width:' + (n / bmax) * 100 +
            '%"></div></div><span class="inbar-val">' + fmt(n) + '</span></div>',
          pct(r.share, 2), fmt(r.sends),
          n && sends !== null ? pct(sends / n) : DASH,
          pct(r.mean_churn_prob),
          num(r.mean_uplift) === null ? DASH : fmt(num(r.mean_uplift) * 100, 2) + '%p',
          fmt(r.mean_clv)
        ]
      };
    }));
  })();

  /* ---------- customers ---------- */
  (function () {
    var ex = B.exclusion_counts || {};
    var REASON = { non_positive_net_value: '예상 순가치 0 이하', uplift_not_above_threshold: 'Uplift 기준 미달' };
    var exText = Object.keys(ex).map(function (k) { return (REASON[k] || k) + ' ' + fmt(ex[k]) + '명'; }).join(' · ');
    var modelExcluded = D.metadata.model_excluded_count;
    hbar($('funnel'), [
      { label: '전체 명부', value: D.metadata.roster_count, text: fmt(D.metadata.roster_count),
        tip: '전체 명부 ' + fmt(D.metadata.roster_count) + '명' + (modelExcluded !== undefined ? '\n모델 제외 ' + fmt(modelExcluded) + '명' : '') },
      { label: '채점 고객', value: B.population_count, text: fmt(B.population_count), tip: '모델 점수가 있는 고객 ' + fmt(B.population_count) + '명' },
      { label: '예산 후보', sub: '정책 제외 ' + fmt(B.excluded_count) + '명', value: B.candidate_count, text: fmt(B.candidate_count),
        tip: '후보 ' + fmt(B.candidate_count) + '명\n제외: ' + exText },
      { label: '발송 선정', value: B.send_count, text: fmt(B.send_count), hl: true,
        tip: 'MILP가 계획 한도 안에서 고른 ' + fmt(B.send_count) + '명\n후보의 ' + pct(B.send_count / B.candidate_count) }
    ], D.metadata.roster_count);

    var STATE = {
      selected: '<span class="pill green">발송 선정</span>',
      not_selected: '<span class="pill">후보 · 미선정</span>',
      model_unavailable: '<span class="pill warn">모델 제외</span>'
    };
    var audit = {};
    D.example_audit.forEach(function (a) { audit[a.customer_id] = a; });
    table($('customer-table'), [
      { label: '고객' }, { label: '결과' }, { label: '사유' }, { label: '업무 세그먼트' },
      { label: '이탈 확률', num: 1 }, { label: '구매 확률 (미발송→발송)', num: 1 }, { label: 'Uplift', num: 1 },
      { label: 'CLV (52주)', num: 1 }, { label: '예상 비용', num: 1 }, { label: '예상 순가치', num: 1 }
    ], D.example_customers.map(function (c) {
      var a = audit[c.customer_id] || {};
      var state = STATE[a.row_state] || '<span class="pill">' + esc(REASON[a.row_state] || a.row_state || DASH) + '</span>';
      return {
        cells: [
          '<span class="mono">' + esc(c.customer_id) + '</span>', state,
          '<span class="mono">' + esc(a.selection_reason || DASH) + '</span>',
          '<span class="mono">' + esc(c.segment) + '</span>',
          pct(c.churn_prob), pct(c.p0) + ' → ' + pct(c.p1),
          fmt(num(c.uplift_score) * 100, 2) + '%p', fmt(c.clv), fmt(a.expected_cost, 2), fmt(c.expected_net_value, 2)
        ]
      };
    }));
  })();

  /* ---------- A/B ---------- */
  (function () {
    var A = D.ab, arms = Object.keys(A.arm_labels);
    var name = function (k) { return k + ' · ' + A.arm_labels[k]; };
    $('ab-sub').textContent = '다섯 실험군, 배정 고객 ' + fmt(A.n_itt) + '명(군별 ' + fmt(A.by_arm[arms[0]].n_itt) +
      '명)의 4주 관측 집계입니다. 기존 Baseline을 재사용한 비교입니다.';

    var prim = A.primary_comparisons;
    var anyReject = prim.some(function (c) { return c.confirmatory_decision !== 'do_not_reject'; });
    $('ab-notice').innerHTML = '<b>' + (anyReject ? '일부 주 비교가 기각 기준을 넘었습니다.' : '주 비교 두 건 모두 유의하지 않습니다.') + '</b> ' +
      prim.map(function (c) {
        return c.baseline_arm + '–' + c.comparison_arm + ' 보정 p=' + fmt(c.adjusted_p_value, 4);
      }).join(', ') + ' (Holm, 가족 알파 ' + A.holm.family_alpha + '). ' +
      (A.confirmatory_approved ? '' : '확증 승인은 나지 않았고, 인과 해석은 검증되지 않았습니다.');

    hbar($('ab-purchase'), arms.map(function (k) {
      var a = A.by_arm[k];
      return { label: name(k), value: a.purchase_rate_itt, text: pct(a.purchase_rate_itt, 2), hl: k === 'D2',
        tip: name(k) + '\n구매 ' + fmt(a.purchase_customers_observed) + '명 / 배정 ' + fmt(a.n_itt) + '명' };
    }));
    hbar($('ab-efficiency'), arms.map(function (k) {
      var e = A.economic_metrics[k], v = num(e.incremental_paid_per_cost);
      return { label: name(k), value: v, text: v === null ? DASH : fmt(v, 2), hl: k === 'D2',
        tip: name(k) + (v === null ? '\n비용 0 · 산출 불가'
          : '\n증분 결제액 ' + fmt(e.incremental_paid_vs_a_minor) + ' ÷ 마케팅 비용 ' + fmt(e.marketing_cost_minor)) };
    }));

    table($('ab-arms'), [
      { label: '실험군' }, { label: '발송', num: 1 }, { label: '수신', num: 1 }, { label: '쿠폰 사용', num: 1 },
      { label: '구매 전환율', num: 1 }, { label: '무세션 비율', num: 1 }, { label: '결제액', num: 1 },
      { label: '마케팅 비용', num: 1 }, { label: 'A 대비 증분 결제액', num: 1 }, { label: '공식 예산 사용률', num: 1 }
    ], arms.map(function (k) {
      var a = A.by_arm[k], e = A.economic_metrics[k];
      return {
        cls: k === 'D2' ? 'is-selected' : '',
        cells: [
          esc(name(k)), fmt(a.n_sent), fmt(a.n_received), fmt(a.n_redeemed_known),
          pct(a.purchase_rate_itt, 2), pct(a.churn_rate_itt, 2), fmt(e.paid_minor),
          fmt(e.marketing_cost_minor) + '<span class="cell-sub">발송 ' + fmt(e.send_fee_minor) + ' + 할인 ' + fmt(e.coupon_discount_minor) + '</span>',
          k === arms[0] ? DASH : fmt(e.incremental_paid_vs_a_minor),
          pct(e.official_budget_utilization)
        ]
      };
    }));

    // Forest plot: one shared, zero-centred scale in percentage points.
    var groups = [
      { title: '주 비교 · 구매 전환율', rows: prim, primary: true },
      { title: '탐색 비교 · 구매 전환율', rows: A.exploratory_purchase },
      { title: '탐색 비교 · 무세션 비율 (정의 확인 대기)', rows: A.exploratory_no_session }
    ];
    var lim = 0;
    groups.forEach(function (g) {
      g.rows.forEach(function (c) {
        lim = Math.max(lim, Math.abs(c.confidence_interval[0]), Math.abs(c.confidence_interval[1]));
      });
    });
    lim = Math.ceil(lim * 100 * 2) / 2 / 100; // round up to 0.5 %p
    var pos = function (v) { return ((v + lim) / (2 * lim)) * 100; };
    var pp = function (v) { return (v > 0 ? '+' : '') + fmt(v * 100, 2); };
    $('ab-forest').innerHTML = groups.map(function (g) {
      return '<div class="forest-group">' + g.title + '</div>' + g.rows.map(function (c) {
        var lo = c.confidence_interval[0], hi = c.confidence_interval[1];
        var p = c.adjusted_p_value !== undefined && c.adjusted_p_value !== null
          ? '보정 p ' + fmt(c.adjusted_p_value, 3) : '원 p ' + fmt(c.raw_p_value, 3);
        return '<div class="forest-row' + (g.primary ? ' primary' : '') + '"' +
          tip(c.comparison_arm + ' − ' + c.baseline_arm + ': ' + pp(c.absolute_difference) + '%p\n95% CI ' + pp(lo) + ' ~ ' + pp(hi) +
            '%p\n블록별 범위 ' + pp(c.block_effect_range[0]) + ' ~ ' + pp(c.block_effect_range[1]) + '%p') + '>' +
          '<div>' + esc(A.arm_labels[c.comparison_arm]) + ' − ' + esc(A.arm_labels[c.baseline_arm]) + '</div>' +
          '<div class="forest-track"><div class="forest-zero" style="left:50%"></div>' +
          '<div class="forest-ci" style="left:' + pos(lo) + '%;width:' + (pos(hi) - pos(lo)) + '%"></div>' +
          '<div class="forest-dot" style="left:' + pos(c.absolute_difference) + '%"></div></div>' +
          '<div class="forest-num">' + pp(c.absolute_difference) + '%p <span class="muted">[' + pp(lo) + ', ' + pp(hi) + ']</span>' +
          '<span class="cell-sub">' + p + '</span></div></div>';
      }).join('');
    }).join('') + '<div class="forest-axis"><div></div><div><span>−' + fmt(lim * 100, 1) + '%p</span><span>0</span><span>+' +
      fmt(lim * 100, 1) + '%p</span></div><div></div></div>';

    // Block × arm budget use.
    var cells = A.block_budget_cells, blocks = [], cols = [];
    cells.forEach(function (c) {
      if (blocks.indexOf(c.block) < 0) blocks.push(c.block);
      if (cols.indexOf(c.arm) < 0) cols.push(c.arm);
    });
    var within = cells.filter(function (c) { return c.verified_within; }).length;
    $('ab-block-sub').textContent = '실제 지출 ÷ 블록 공식 예산. ' + cells.length + '개 셀 중 ' + within + '개가 예산 안입니다.';
    table($('ab-blocks'), [{ label: '블록' }].concat(cols.map(function (a) { return { label: name(a), num: 1 }; })),
      blocks.map(function (b) {
        return { cells: [b].concat(cols.map(function (a) {
          var c = cells.filter(function (x) { return x.block === b && x.arm === a; })[0];
          if (!c) return DASH;
          var use = num(c.realized_spend) / num(c.official_budget);
          return '<span' + tip(b + ' · ' + name(a) + '\n지출 ' + fmt(c.realized_spend) + ' / 예산 ' + fmt(c.official_budget, 2) +
            (c.verified_within ? '' : '\n초과 ' + fmt(c.known_excess))) + '>' +
            (c.verified_within ? '' : '<span class="pill warn">초과</span> ') + pct(use) + '</span>';
        })) };
      }));

    table($('ab-power'), [
      { label: '비교' }, { label: '가정 기준율', num: 1 }, { label: 'MDE', num: 1 },
      { label: '검열 비율', num: 1 }, { label: '군별 분석 수', num: 1 }, { label: '근사 검정력', num: 1 }
    ], A.power_reference.results.map(function (r) {
      return { cells: [
        r.comparison.join('–'), pct(r.baseline_rate, 2), '+' + fmt(r.mde_absolute * 100, 1) + '%p',
        pct(r.censoring_fraction, 0), fmt(r.analyzed_per_arm), pct(r.approximate_power)
      ] };
    }));
  })();

  /* ---------- algorithm comparison ---------- */
  (function () {
    var K = D.benchmark, all = K.summary_by_budget.all, S = K.separate_scaling_diagnostic_b01_100pct;
    $('algo-sub').textContent = '동일 입력 ' + all.count + '건(5개 블록 × D1·D2 코호트 × 예산 3종)에서 Greedy · MILP · 정확 탐색을 비교했습니다.';
    $('algo-tiles').innerHTML = [
      { label: 'MILP = 정확 최적', value: all.milp_equal_exact + ' / ' + all.count, note: '수치 승인 ' + all.milp_numerically_approved + '건', dark: true },
      { label: 'Greedy 평균 달성률', value: fmt(all.greedy_attainment_mean_pct, 2) + '%', note: '최저 ' + fmt(all.greedy_attainment_min_pct, 2) + '%' },
      { label: 'Greedy 실행시간 중앙값', value: fmt(all.greedy_original_execution_median_s, 3) + '초', note: '2,000명 단위 비교' },
      { label: 'MILP 실행시간 중앙값', value: fmt(all.milp_original_execution_median_s, 2) + '초', note: 'Greedy의 약 ' +
        fmt(all.milp_original_execution_median_s / all.greedy_original_execution_median_s, 0) + '배' }
    ].map(function (t) {
      return '<div class="tile' + (t.dark ? ' dark' : '') + '"><div class="tile-label">' + t.label +
        '</div><div class="tile-value">' + t.value + '</div><div class="tile-note">' + t.note + '</div></div>';
    }).join('');

    var LABEL = { all: '전체', budget_050: '예산 50%', budget_100: '예산 100%', budget_200: '예산 200%' };
    table($('algo-table'), [
      { label: '예산' }, { label: '건수', num: 1 }, { label: '정확 최적 증명', num: 1 }, { label: 'MILP = 정확', num: 1 },
      { label: 'MILP < 정확', num: 1 }, { label: 'Greedy 달성률 (평균)' }, { label: '최저', num: 1 },
      { label: 'Greedy 중앙값', num: 1 }, { label: 'MILP 중앙값', num: 1 }
    ], Object.keys(K.summary_by_budget).map(function (k) {
      var r = K.summary_by_budget[k];
      // Bar zoomed to 99–100% so sub-percent gaps are visible; the label carries the value.
      var w = Math.max(0, (num(r.greedy_attainment_mean_pct) - 99) * 100);
      return {
        cls: k === 'all' ? 'is-selected' : '',
        cells: [
          LABEL[k] || esc(k), fmt(r.count), fmt(r.exact_proven), fmt(r.milp_equal_exact), fmt(r.milp_below_exact),
          '<div class="inbar"' + tip('막대 범위 99%–100%\n평균 ' + fmt(r.greedy_attainment_mean_pct, 3) + '% · 중앙값 ' +
            fmt(r.greedy_attainment_median_pct, 3) + '%') + '><div class="inbar-track"><div class="inbar-fill green" style="width:' + w +
            '%"></div></div><span class="inbar-val">' + fmt(r.greedy_attainment_mean_pct, 2) + '%</span></div>',
          fmt(r.greedy_attainment_min_pct, 2) + '%',
          fmt(r.greedy_original_execution_median_s, 3) + '초', fmt(r.milp_original_execution_median_s, 2) + '초'
        ]
      };
    }));

    var P = K.production_selection;
    kv($('algo-selection'), [
      ['기본 알고리즘', '<span class="pill green">' + esc(P.default) + '</span>'],
      ['선택 이유', '예산 안에서 예상 순가치 우선'],
      ['Greedy', '빠른 대안 · 벤치마크'],
      ['정확 Branch-and-Bound', '오프라인 증명용'],
      ['Greedy 초기해 + 정확 탐색', '향후 연구 · 기본값 아님']
    ].concat(Object.keys(K.numeric_vs_exact).map(function (k) {
      return [k.replace(/_/g, ' · '), esc(K.numeric_vs_exact[k])];
    })));
    kv($('algo-scale'), [
      ['Greedy 실행', fmt(S.greedy_exec_seconds, 3) + '초'],
      ['MILP 실행', fmt(S.milp_exec_seconds, 2) + '초'],
      ['정확 탐색', fmt(S.search_seconds, 3) + '초 · 노드 ' + fmt(S.nodes_examined)],
      ['전역 최적성 증명', S.optimality_proven ? '<span class="pill green">증명됨 · Gap ' + esc(S.absolute_gap) + '</span>' : '미증명'],
      ['선정 고객', fmt(S.best_selected_count) + '명 (MILP ' + fmt(S.milp_selected_count) + '명)'],
      ['정확 최적 순가치', fmt(S.exact_net_value_minor, 2)],
      ['Greedy 대비 차이', '+' + fmt(S.delta_vs_greedy_minor, 2)]
    ]);
  })();

  /* ---------- run info ---------- */
  (function () {
    var M = D.metadata, V = D.validation;
    var line = function (k, v, g) {
      return '<span class="k">' + (k + ':').padEnd(28) + '</span>' + (g ? '<span class="g">' + esc(v) + '</span>' : esc(v));
    };
    $('run-code').innerHTML = [
      line('engine', M.engine + (M.weekly_v2 ? ' · weekly-v2' : '')),
      line('allocation_objective', M.allocation_objective),
      line('policy', B.policy_id + ' · ' + B.policy_version),
      line('as_of_at', B.as_of_at),
      line('roster / analyzed', M.roster_count + ' / ' + M.analyzed_count),
      line('cost_definition', M.cost_metadata.definition_id),
      line('reserve_percentage', B.reserve_percentage + '%'),
      line('cli_wall_seconds', fmt(V.cli_wall_seconds, 1) + ' (returncode ' + V.cli_returncode + ')'),
      line('dispatch_authorized', String(B.dispatch_authorized), true),
      line('policy_effect_verified', String(M.policy_effect_verified)),
      line('configuration_fingerprint', B.configuration_fingerprint),
      line('decision_fingerprint', B.decision_fingerprint),
      line('dataset_id', B.dataset_id)
    ].join('\n');
  })();

  /* ---------- tooltip ---------- */
  var tt = $('tooltip');
  document.addEventListener('mousemove', function (e) {
    var t = e.target.closest ? e.target.closest('[data-tip]') : null;
    if (!t) { tt.hidden = true; return; }
    tt.textContent = t.getAttribute('data-tip');
    tt.hidden = false;
    var w = tt.offsetWidth, h = tt.offsetHeight;
    var x = Math.min(e.clientX + 14, window.innerWidth - w - 8);
    var y = e.clientY + 18 + h > window.innerHeight ? e.clientY - h - 10 : e.clientY + 18;
    tt.style.left = Math.max(8, x) + 'px';
    tt.style.top = y + 'px';
  });
  document.addEventListener('mouseleave', function () { tt.hidden = true; });
})();
