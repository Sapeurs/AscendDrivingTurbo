<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { getTaskDetail, getTaskProgress, getTaskResults, startTask, pauseTask, resumeTask, retryTask, cancelTask, exportResults } from '../../api'
import { TASK_STATUS, TASK_TYPE_MAP } from '../../utils/meta'
import { setHeaderAction, clearHeaderAction } from '../../stores/app'

defineOptions({ name: 'TaskDetail' })

const route = useRoute()
const router = useRouter()
const id = computed(() => Number(route.params.id))
const isScore = computed(() => route.query.score === '1')

const task = ref(null)
const progress = ref({ rows: [] })
const results = ref([])
const loading = ref(false)
const isMock = computed(() => results.value.some((r) => r?.detail?.mode === 'mock'))
const status = computed(() => task.value?.status)
const isRunning = computed(() => status.value === 'running' || status.value === 'paused')

const totalItems = computed(() => (progress.value.rows || []).reduce((s, r) => s + (r.total_items || 0), 0))
const completedItems = computed(() => (progress.value.rows || []).reduce((s, r) => s + (r.completed_items || 0), 0))
const overallPct = computed(() => totalItems.value ? Math.round(completedItems.value / totalItems.value * 100) : 0)

const progressGroups = computed(() => {
  const map = new Map()
  ;(progress.value.rows || []).forEach((r) => {
    const key = r.eval_name || '未命名评测集'
    if (!map.has(key)) map.set(key, [])
    map.get(key).push(r)
  })
  return [...map.entries()].map(([name, list]) => ({ name, list }))
})

const scoreTree = computed(() => {
  const map = new Map()
  for (const r of results.value) {
    const key = `${r.eval_name}||${r.model_name}`
    if (!map.has(key)) map.set(key, { eval_name: r.eval_name, model_name: r.model_name, overall: null, domains: [] })
    const node = map.get(key)
    if (r.domain === 'overall') node.overall = r
    else node.domains.push(r)
  }
  return [...map.values()].map((n) => {
    const row = {
      key: `${n.eval_name}||${n.model_name}`, is_overall: true,
      eval_name: n.eval_name, model_name: n.model_name,
      score: n.overall ? n.overall.score : null,
      total_count: n.overall ? n.overall.total_count : 0,
      valid_count: n.overall ? n.overall.valid_count : 0,
    }
    if (n.domains.length) row.children = n.domains.map((d) => ({ key: `${n.eval_name}||${n.model_name}||${d.domain}`, is_overall: false, domain: d.domain, score: d.score }))
    return row
  })
})

const modelScores = computed(() => {
  const map = new Map()
  for (const row of scoreTree.value) {
    if (!map.has(row.model_name)) map.set(row.model_name, { name: row.model_name, scores: [], total: 0, valid: 0 })
    const m = map.get(row.model_name)
    if (row.score != null) m.scores.push({ eval_name: row.eval_name, score: row.score })
    m.total += row.total_count || 0
    m.valid += row.valid_count || 0
  }
  const arr = [...map.values()].map(m => ({
    ...m,
    avg: m.scores.length ? (m.scores.reduce((s, x) => s + x.score, 0) / m.scores.length).toFixed(3) : '-',
    avgNum: m.scores.length ? m.scores.reduce((s, x) => s + x.score, 0) / m.scores.length : null,
  }))
  arr.sort((a, b) => (b.avgNum ?? -1) - (a.avgNum ?? -1))
  return arr.map((m, i) => ({ ...m, rank: i + 1 }))
})

// 得分矩阵：行=评测集，列=模型
const scoreMatrix = computed(() => {
  const evalSet = new Map()
  const modelList = []
  const modelSet = new Set()
  for (const r of results.value) {
    if (r.domain !== 'overall') continue
    if (!evalSet.has(r.eval_name)) evalSet.set(r.eval_name, {})
    evalSet.get(r.eval_name)[r.model_name] = r.score
    if (!modelSet.has(r.model_name)) { modelSet.add(r.model_name); modelList.push(r.model_name) }
  }
  return {
    models: modelList,
    rows: [...evalSet.entries()].map(([name, scores]) => ({ name, scores })),
  }
})

function scoreColor(s) {
  if (s == null) return ''
  if (s >= 0.8) return '#10b981'
  if (s >= 0.6) return '#f59e0b'
  if (s >= 0.4) return '#f97316'
  return '#ef4444'
}

function statusColor() {
  return TASK_STATUS[status.value]?.color || '#94a3b8'
}

async function load() {
  loading.value = true
  try {
    task.value = await getTaskDetail(id.value)
    if (isRunning.value) progress.value = await getTaskProgress(id.value)
    else if (status.value === 'completed') { results.value = await getTaskResults(id.value); progress.value = await getTaskProgress(id.value) }
    else if (['failed', 'cancelled'].includes(status.value)) progress.value = await getTaskProgress(id.value)
    updateHeaderAction()
  } finally { loading.value = false }
}

function updateHeaderAction() {
  const s = status.value
  if (s === 'pending') setHeaderAction({ label: '启动', icon: 'VideoPlay', onAction: doStart })
  else if (s === 'running') setHeaderAction({ label: '暂停', icon: 'VideoPause', onAction: doPause })
  else if (s === 'paused') setHeaderAction({ label: '恢复', icon: 'VideoPlay', onAction: doResume })
  else if (s === 'failed' || s === 'cancelled') setHeaderAction({ label: '重启', icon: 'RefreshRight', onAction: doRetry })
  else clearHeaderAction()
}

async function doStart() { await startTask(id.value); ElMessage.success('已启动'); load() }
async function doPause() { await pauseTask(id.value); ElMessage.success('已暂停'); load() }
async function doResume() { await resumeTask(id.value); ElMessage.success('已恢复'); load() }
async function doRetry() { await retryTask(id.value); ElMessage.success('已重启'); load() }
async function doCancel() { await cancelTask(id.value); ElMessage.success('已取消'); load() }

let timer = null
function startPolling() { timer = setInterval(() => { if (isRunning.value) load() }, 3000) }
function pct(r) { return r.total_items ? Math.round((r.completed_items / r.total_items) * 100) : 0 }
function openItems(row) { router.push({ name: 'task-items', params: { id: id.value }, query: { eval_name: row.eval_name, model_name: row.model_name } }) }

function copyId() {
  navigator.clipboard?.writeText(String(task.value?.id || ''))
  ElMessage.success('任务 ID 已复制')
}

async function doExport() {
  try {
    const blob = await exportResults(id.value, 'csv')
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `task-${id.value}-results.csv`
    a.click()
    URL.revokeObjectURL(url)
    ElMessage.success('导出成功')
  } catch {
    ElMessage.warning('导出失败')
  }
}

function fmtTime(s) {
  if (!s) return '-'
  if (s < 60) return s.toFixed(1) + 's'
  const m = Math.floor(s / 60)
  const sec = Math.round(s % 60)
  return `${m}m ${sec}s`
}

onMounted(() => { load(); startPolling() })
onBeforeUnmount(() => { clearInterval(timer); clearHeaderAction() })
</script>

<template>
  <div v-loading="loading" class="task-detail">
    <!-- 骨架屏 -->
    <div v-if="loading && !task" class="skeleton">
      <div class="sk-hero"><div class="sk-line sk-title" style="width: 260px"></div><div class="sk-line sk-tag" style="width: 60px"></div></div>
      <div class="sk-strip"><div class="sk-line" v-for="i in 4" :key="i" :style="{ width: '80px', height: '32px' }"></div></div>
      <div class="sk-body"><div class="sk-line" style="width: 100%; height: 8px"></div><div class="sk-line" style="width: 60%; height: 8px; margin-top: 8px"></div></div>
    </div>

    <div v-if="task" class="page">
      <!-- 顶部状态条 -->
      <div class="accent-bar" :style="{ '--accent': statusColor() }"></div>

      <!-- Hero 头部 -->
      <header class="hero">
        <div class="hero-row">
          <el-button text size="small" class="back-btn" @click="router.push('/tasks')">
            <el-icon style="margin-right: 4px"><ArrowLeft /></el-icon>返回
          </el-button>
          <div class="hero-title-group">
            <h1 class="hero-title">{{ task.task_name }}</h1>
            <span class="hero-id" @click="copyId" tabindex="0" @keydown.enter="copyId">
              #{{ task.id }}<el-icon class="hero-id-icon"><CopyDocument /></el-icon>
            </span>
          </div>
          <div class="hero-tags">
            <span class="status-pill" :style="{ '--pill-bg': statusColor() + '22', '--pill-fg': statusColor() }">
              <span class="status-dot" :style="{ background: statusColor() }"></span>
              {{ TASK_STATUS[task.status]?.label }}
            </span>
            <span class="type-pill">{{ TASK_TYPE_MAP[task.task_type]?.label || task.task_type }}</span>
          </div>
          <div class="hero-spacer"></div>
          <div class="hero-actions">
            <button v-if="task.status === 'completed'" class="btn-primary" @click="doExport"><el-icon><Download /></el-icon>导出</button>
            <button v-if="isRunning" class="btn-danger" @click="doCancel">取消</button>
          </div>
        </div>

        <!-- 统计条 -->
        <div class="stat-strip">
          <div class="stat-item"><span class="stat-label">耗时</span><span class="stat-value tabular-nums">{{ fmtTime(task.elapsed_seconds) }}</span></div>
          <span class="stat-sep"></span>
          <div class="stat-item"><span class="stat-label">创建人</span><span class="stat-value">{{ task.created_by || '-' }}</span></div>
          <span class="stat-sep"></span>
          <div class="stat-item"><span class="stat-label">创建时间</span><span class="stat-value tabular-nums">{{ task.created_at ? task.created_at.slice(0, 16).replace('T', ' ') : '-' }}</span></div>
          <span class="stat-sep"></span>
          <div class="stat-item"><span class="stat-label">并发</span><span class="stat-value tabular-nums">{{ task.n_threads }}</span></div>
          <template v-if="task.grader_model"><span class="stat-sep"></span><div class="stat-item"><span class="stat-label">裁判</span><span class="stat-value">{{ task.grader_model }}</span></div></template>
        </div>
      </header>

      <!-- 内容区 -->
      <div class="content">
        <!-- 进度 -->
        <section v-if="isRunning || ['failed', 'cancelled'].includes(task.status)" class="block">
          <div class="block-head">
            <span class="block-title">执行进度</span>
            <span v-if="isRunning" class="live-badge"><span class="live-dot"></span>LIVE</span>
          </div>

          <div v-if="totalItems" class="overview-bar">
            <div class="ob-info">
              <span class="ob-count tabular-nums"><b>{{ completedItems }}</b><span class="ob-total"> / {{ totalItems }}</span></span>
              <span class="ob-label">条样本已完成</span>
            </div>
            <span class="ob-pct tabular-nums">{{ overallPct }}<small>%</small></span>
          </div>
          <div v-if="totalItems" class="big-bar" :class="{ running: isRunning }"><div class="big-bar-fill" :style="{ width: overallPct + '%' }"></div></div>

          <!-- 多评测集分组 -->
          <div v-if="progressGroups.length > 1" class="prog-groups">
            <div v-for="g in progressGroups" :key="g.name" class="prog-group">
              <div class="pg-head">
                <span class="pg-name">{{ g.name }}</span>
                <span class="pg-summary tabular-nums">{{ g.list.reduce((s, r) => s + (r.completed_items || 0), 0) }}/{{ g.list.reduce((s, r) => s + (r.total_items || 0), 0) }}</span>
              </div>
              <div class="pg-models">
                <div v-for="r in g.list" :key="r.model_name" class="pgm">
                  <span class="pgm-name">{{ r.model_name }}</span>
                  <div class="pgm-track"><div class="pgm-fill" :style="{ width: pct(r) + '%', '--fill': pct(r) >= 100 ? '#10b981' : statusColor() }"></div></div>
                  <span class="pgm-pct tabular-nums">{{ pct(r) }}%</span>
                  <span v-if="isRunning && pct(r) < 100" class="pgm-live"></span>
                </div>
              </div>
            </div>
          </div>

          <!-- 单评测集 -->
          <div v-else class="prog-list">
            <div v-for="r in (progress.rows || [])" :key="r.eval_name + r.model_name" class="prog-card">
              <div class="pc-head"><span class="pc-model">{{ r.model_name }}</span><span v-if="r.current_score" class="pc-score tabular-nums" :style="{ color: scoreColor(r.current_score) }">{{ r.current_score.toFixed(3) }}</span></div>
              <div class="pc-track"><div class="pc-fill" :style="{ width: pct(r) + '%', '--fill': pct(r) >= 100 ? '#10b981' : statusColor() }"></div></div>
              <div class="pc-foot tabular-nums">{{ r.completed_items }}/{{ r.total_items }} 条 · {{ pct(r) }}%</div>
            </div>
          </div>

          <el-empty v-if="!(progress.rows || []).length" description="暂无进度记录" :image-size="48" />
        </section>

        <!-- Alerts -->
        <div class="alert-area">
          <el-alert v-if="isScore" type="info" :closable="false" show-icon title="人工打分" description="人工评测打分流程（后端评分接口待接入）。" />
          <el-alert v-if="task.status === 'failed'" type="error" :closable="false" show-icon :title="task.error_message || '任务失败'" />
          <el-alert v-if="task.status === 'completed' && isMock" type="warning" show-icon :closable="false" title="Mock 模式：以下得分为模拟数据" />
        </div>

        <!-- 得分结果（合并明细） -->
        <template v-if="task.status === 'completed'">
          <div class="block-head"><span class="block-title">得分结果</span></div>
          <el-table :data="scoreTree" size="small" row-key="key" default-expand-all :tree-props="{ children: 'children' }" class="detail-table">
            <el-table-column label="评测集 / 领域" min-width="160">
              <template #default="{ row }">
                <span v-if="row.is_overall" class="cell-eval">{{ row.eval_name }}</span>
                <span v-else class="cell-domain">{{ row.domain }}</span>
              </template>
            </el-table-column>
            <el-table-column prop="model_name" label="模型" min-width="120" show-overflow-tooltip />
            <el-table-column label="得分" min-width="80" align="center">
              <template #default="{ row }">
                <span class="dt-score tabular-nums" :style="{ color: scoreColor(row.score), fontWeight: row.is_overall ? 700 : 400 }">{{ row.score != null ? row.score.toFixed(2) : '-' }}</span>
              </template>
            </el-table-column>
            <el-table-column label="有效样本" min-width="90" align="center">
              <template #default="{ row }">
                <span v-if="row.is_overall && row.total_count" class="tabular-nums">{{ row.valid_count }}/{{ row.total_count }}</span>
                <span v-else>-</span>
              </template>
            </el-table-column>
            <el-table-column label="完成率" min-width="80" align="center">
              <template #default="{ row }">
                <span v-if="row.is_overall && row.total_count" class="tabular-nums">{{ Math.round(row.valid_count / row.total_count * 100) }}%</span>
                <span v-else>-</span>
              </template>
            </el-table-column>
            <el-table-column label="操作" min-width="70" fixed="right" align="center">
              <template #default="{ row }"><el-button v-if="row.is_overall" link type="primary" size="small" @click="openItems(row)">明细</el-button></template>
            </el-table-column>
          </el-table>
        </template>

        <div v-else-if="task.status === 'completed' && !results.length && !loading" class="empty-zone"><el-empty description="暂无评测结果数据" :image-size="80" /></div>
      </div>
    </div>
    <el-empty v-else-if="!loading" description="任务不存在" />
  </div>
</template>

<style scoped>
/* ============================================================
   TaskDetail — 深色卡片 + 柔光渐变 + 数据驱动排版
   ============================================================ */

.task-detail { min-height: 200px; }

.page {
  position: relative;
  background: var(--bg-card);
  border-radius: 14px;
  border: 1px solid var(--border-color);
  overflow: hidden;
}

/* 顶部状态条 */
.accent-bar {
  height: 4px;
  background: var(--accent);
  opacity: 0.9;
}

/* ===== Hero ===== */
.hero {
  padding: 24px 28px 20px;
  background: linear-gradient(135deg, rgba(99, 102, 241, 0.04), rgba(129, 140, 248, 0.06) 60%, transparent);
  border-bottom: 1px solid var(--border-color);
}
.hero-row {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.back-btn {
  color: var(--text-secondary);
  padding-left: 0;
  flex-shrink: 0;
}

.hero-title-group {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}
.hero-title {
  font-size: 20px;
  font-weight: 700;
  color: var(--text-primary);
  margin: 0;
  line-height: 1.3;
  letter-spacing: -0.015em;
}
.hero-id {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  font-size: 12px;
  font-weight: 500;
  color: var(--text-secondary);
  background: var(--bg-page);
  padding: 3px 8px;
  border-radius: 6px;
  cursor: pointer;
  outline: none;
  white-space: nowrap;
  transition: all 0.2s cubic-bezier(0.25, 1, 0.5, 1);
}
.hero-id:hover { color: var(--primary-color); background: var(--primary-light); }
.hero-id:focus-visible { box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.3); }
.hero-id-icon { font-size: 11px; opacity: 0; transition: opacity 0.2s; }
.hero-id:hover .hero-id-icon { opacity: 0.5; }

.hero-tags {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}
.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 6px;
  background: var(--pill-bg);
  color: var(--pill-fg);
}
.status-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  flex-shrink: 0;
}
.type-pill {
  font-size: 11px;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 999px;
  background: var(--bg-page);
  color: var(--text-secondary);
  border: 1px solid var(--border-color);
}
.hero-spacer { flex: 1; }
.hero-actions { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }

.btn-primary {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 30px;
  padding: 0 14px;
  border: none;
  border-radius: 8px;
  background: linear-gradient(135deg, #6366f1, #818cf8);
  color: #fff;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  transition: all 0.2s cubic-bezier(0.25, 1, 0.5, 1);
}
.btn-primary:hover { transform: translateY(-1px); box-shadow: 0 4px 14px rgba(99, 102, 241, 0.25); }
.btn-primary .el-icon { font-size: 14px; }
.btn-danger {
  height: 30px;
  padding: 0 14px;
  border: 1px solid #ef4444;
  border-radius: 8px;
  background: transparent;
  color: #ef4444;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.2s cubic-bezier(0.25, 1, 0.5, 1);
}
.btn-danger:hover { background: #ef4444; color: #fff; }

/* 统计条 */
.stat-strip {
  display: flex;
  align-items: center;
  gap: 0;
  margin-top: 16px;
  padding-top: 16px;
  border-top: 1px solid var(--border-light);
}
.stat-item {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 0 20px;
}
.stat-item:first-child { padding-left: 0; }
.stat-sep {
  width: 1px;
  height: 28px;
  background: var(--border-light);
  flex-shrink: 0;
}
.stat-label {
  font-size: 11px;
  font-weight: 500;
  color: var(--text-secondary);
}
.stat-value {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* ===== 内容区 ===== */
.content { padding: 0 28px 28px; }

.block { margin-top: 20px; }
.block-gap { margin-top: 24px; }
.block-head {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
  margin-top: 20px;
}
.block-title {
  font-size: 15px;
  font-weight: 700;
  color: var(--text-primary);
}
.live-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 10px;
  font-weight: 700;
  color: #10b981;
  background: rgba(16, 185, 129, 0.1);
  padding: 2px 8px;
  border-radius: 999px;
  letter-spacing: 0.05em;
}
.live-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #10b981;
  animation: livePulse 1.5s ease-in-out infinite;
}

/* 总览进度条 */
.overview-bar {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  margin-bottom: 8px;
}
.ob-info { display: flex; align-items: baseline; gap: 8px; }
.ob-count { font-size: 13px; color: var(--text-secondary); }
.ob-count b { font-size: 18px; font-weight: 700; color: var(--text-primary); }
.ob-total { color: var(--text-secondary); }
.ob-label { font-size: 12px; color: var(--text-secondary); }
.ob-pct {
  font-size: 28px;
  font-weight: 700;
  color: var(--primary-color);
  line-height: 1;
}
.ob-pct small { font-size: 14px; opacity: 0.6; }

.big-bar {
  height: 10px;
  border-radius: 5px;
  background: var(--bg-page);
  overflow: hidden;
  position: relative;
  margin-bottom: 16px;
}
.big-bar.running::after {
  content: '';
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, transparent, rgba(99, 102, 241, 0.2), transparent);
  animation: shimmer 1.5s infinite;
}
.big-bar-fill {
  height: 100%;
  border-radius: 5px;
  background: linear-gradient(90deg, #6366f1, #818cf8);
  transition: width 0.5s cubic-bezier(0.25, 1, 0.5, 1);
}

/* 进度分组 */
.prog-groups { display: flex; flex-direction: column; gap: 14px; }
.prog-group {
  border-left: 3px solid var(--border-color);
  padding-left: 14px;
  transition: border-color 0.2s;
}
.prog-group:hover { border-left-color: var(--primary-color); }
.pg-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}
.pg-name { font-size: 13px; font-weight: 600; color: var(--text-primary); }
.pg-summary { font-size: 11px; font-weight: 500; color: var(--text-secondary); }
.pg-models { display: flex; flex-direction: column; gap: 6px; }
.pgm {
  display: flex;
  align-items: center;
  gap: 10px;
}
.pgm-name {
  font-size: 12px;
  font-weight: 500;
  color: var(--text-secondary);
  width: 120px;
  flex-shrink: 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.pgm-track {
  flex: 1;
  height: 6px;
  border-radius: 3px;
  background: var(--bg-page);
  overflow: hidden;
}
.pgm-fill {
  height: 100%;
  border-radius: 3px;
  background: var(--fill);
  transition: width 0.5s cubic-bezier(0.25, 1, 0.5, 1);
}
.pgm-pct {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
  width: 36px;
  text-align: right;
  flex-shrink: 0;
}
.pgm-live {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--primary-color);
  flex-shrink: 0;
  animation: livePulse 1.5s ease-in-out infinite;
}

/* 紧凑列表 */
.prog-list { display: flex; flex-direction: column; gap: 10px; }
.prog-card {
  padding: 12px 14px;
  border-radius: 8px;
  background: var(--bg-page);
  transition: background 0.2s;
}
.prog-card:hover { background: var(--primary-light); }
.pc-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}
.pc-model { font-size: 13px; font-weight: 600; color: var(--text-primary); }
.pc-score { font-size: 14px; font-weight: 700; }
.pc-track {
  height: 6px;
  border-radius: 3px;
  background: var(--bg-card);
  overflow: hidden;
}
.pc-fill {
  height: 100%;
  border-radius: 3px;
  background: var(--fill);
  transition: width 0.5s cubic-bezier(0.25, 1, 0.5, 1);
}
.pc-foot { font-size: 11px; color: var(--text-secondary); margin-top: 6px; }

/* 标签区 */
.tag-row {
  display: flex;
  align-items: flex-start;
  gap: 0;
}
.tag-col {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 0 24px;
  flex: 1;
  min-width: 0;
}
.tag-col:first-child { padding-left: 0; }
.tag-col:last-child { padding-right: 0; }
.tag-sep {
  width: 1px;
  align-self: stretch;
  background: var(--border-light);
  flex-shrink: 0;
}
.tag-head {
  font-size: 11px;
  font-weight: 600;
  color: var(--text-secondary);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.tag-list { display: flex; flex-wrap: wrap; gap: 6px; }
.tag-model {
  font-size: 12px;
  font-weight: 500;
  padding: 4px 10px;
  border-radius: 6px;
  background: var(--primary-light);
  color: var(--primary-dark);
  transition: box-shadow 0.2s;
}
.tag-model:hover { box-shadow: 0 2px 8px rgba(99, 102, 241, 0.15); }
.tag-eval {
  font-size: 12px;
  font-weight: 500;
  padding: 4px 10px;
  border-radius: 6px;
  background: var(--success-light);
  color: #166534;
  transition: box-shadow 0.2s;
}
.tag-eval:hover { box-shadow: 0 2px 8px rgba(16, 185, 129, 0.15); }

/* Alerts */
.alert-area {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 16px;
}
.alert-area:empty { display: none; }

/* ===== 得分结果表 ===== */
.score-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
  border: 1px solid var(--border-color);
  border-radius: 8px;
  overflow: hidden;
}
.score-table th, .score-table td {
  padding: 8px 12px;
  text-align: center;
  border-bottom: 1px solid var(--border-light);
  white-space: nowrap;
}
.score-table th {
  font-weight: 600;
  color: var(--text-secondary);
  background: var(--bg-page);
  font-size: 12px;
}
.score-table th:first-child { text-align: left; }
.st-model { text-align: left; max-width: 200px; }
.st-model-cell {
  text-align: left;
  font-weight: 600;
  color: var(--text-primary);
  max-width: 200px;
  overflow: hidden;
  text-overflow: ellipsis;
}
.st-avg { width: 72px; }
.st-avg-cell { width: 72px; }
.st-score-cell { min-width: 60px; }
.st-val { font-weight: 700; }
.st-avg-val { font-weight: 700; font-size: 15px; }
.score-table tbody tr:hover td { background: var(--bg-page); }
.score-table tbody tr.top td { background: rgba(16, 185, 129, 0.04); }
.score-table tbody tr.top .st-model-cell { color: #10b981; }
.score-table tbody tr:last-child td { border-bottom: none; }

/* ===== 矩阵 ===== */
.matrix-scroll {
  overflow-x: auto;
  margin-bottom: 8px;
}
.matrix {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
  border: 1px solid var(--border-color);
  border-radius: 8px;
  overflow: hidden;
}
.matrix th, .matrix td {
  padding: 10px 14px;
  text-align: center;
  border-bottom: 1px solid var(--border-light);
}
.matrix th {
  font-weight: 600;
  color: var(--text-secondary);
  background: var(--bg-page);
  font-size: 12px;
  white-space: nowrap;
}
.mx-corner, .mx-row-head { text-align: left; }
.mx-row-head { font-weight: 500; color: var(--text-primary); font-size: 12px; white-space: nowrap; }
.mx-model { max-width: 180px; overflow: hidden; text-overflow: ellipsis; }
.mx-cell { min-width: 72px; }
.mx-val { font-size: 15px; font-weight: 700; }
.mx-na { color: var(--text-placeholder); }
.mx-avg-row td { border-top: 2px solid var(--border-color); }
.mx-avg-row .mx-row-head { font-weight: 700; }
.mx-avg { font-size: 16px; font-weight: 700; }
.matrix tbody tr:hover td { background: var(--bg-page); }

/* 详细表 */
.detail-table {
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--border-color);
}
.cell-eval { font-weight: 600; color: var(--text-primary); font-size: 13px; }
.cell-domain { color: var(--text-secondary); font-size: 12px; padding-left: 20px; }
:deep(tr.el-table__row--level-1 > td.el-table__cell) { background: var(--bg-page); }

/* 完成率 */
.cr { display: inline-flex; align-items: center; gap: 8px; }
.cr-bar { width: 48px; height: 4px; border-radius: 2px; background: var(--bg-page); overflow: hidden; }
.cr-fill { height: 100%; border-radius: 2px; background: linear-gradient(90deg, #6366f1, #818cf8); transition: width 0.4s; }

/* 空结果 */
.empty-zone { padding: 32px 0; }

/* 骨架屏 */
.skeleton {
  padding: 24px 28px;
  background: var(--bg-card);
  border-radius: 14px;
  border: 1px solid var(--border-color);
}
.sk-hero { display: flex; align-items: center; gap: 8px; margin-bottom: 20px; }
.sk-title { height: 22px; border-radius: 4px; }
.sk-tag { height: 20px; border-radius: 4px; }
.sk-strip { display: flex; gap: 20px; padding-bottom: 20px; border-bottom: 1px solid var(--border-light); margin-bottom: 20px; }
.sk-body { }
.sk-line {
  border-radius: 4px;
  background: linear-gradient(90deg, var(--bg-page) 25%, var(--border-color) 37%, var(--bg-page) 63%);
  background-size: 400% 100%;
  animation: skLoad 1.4s ease infinite;
}

/* 动画 */
@keyframes livePulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.3; transform: scale(0.7); } }
@keyframes shimmer { 0% { transform: translateX(-100%); } 100% { transform: translateX(100%); } }
@keyframes skLoad { 0% { background-position: 100% 50%; } 100% { background-position: 0 50%; } }

/* 响应式 */
@media (max-width: 800px) {
  .hero { padding: 16px; }
  .content { padding: 0 16px 16px; }
  .hero-row { flex-direction: column; align-items: stretch; }
  .hero-actions { justify-content: flex-end; }
  .stat-strip { flex-wrap: wrap; gap: 12px; }
  .stat-sep { display: none; }
  .stat-item { padding: 0; }
  .tag-row { flex-direction: column; gap: 16px; }
  .tag-sep { width: 100%; height: 1px; }
  .tag-col { padding: 0; }
  .rank-grid { grid-template-columns: 1fr; }
}
@media (max-width: 600px) {
  .hero-title { font-size: 16px; }
  .ob-pct { font-size: 22px; }
  .rc-avg-num { font-size: 26px; }
  .block-title { font-size: 14px; }
}

/* reduced-motion */
@media (prefers-reduced-motion: reduce) {
  .big-bar.running::after, .live-dot, .pgm-live, .sk-line { animation: none; }
  .rank-card:hover { transform: none; }
}
</style>
