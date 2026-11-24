<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import * as echarts from 'echarts'
import { ElMessage } from 'element-plus'
import { getTasks, getEvals, compareTasks } from '../../api'
import { MODEL_TYPES } from '../../utils/meta'

defineOptions({ name: 'Compare' })

const activeType = ref('llm')
const evals = ref([])
const tasks = ref([])
const selectedEval = ref('')
const selectedIds = ref([])
const compareData = ref(null)
const barMode = ref('overall')

const barEl = ref(null)
const radarEl = ref(null)
const perfEl = ref(null)
let barChart = null
let radarChart = null
let perfChart = null

const COLORS = ['#6366f1', '#8b5cf6', '#10b981', '#f59e0b', '#06b6d4', '#ef4444']

const availableEvals = computed(() => evals.value.filter((e) => e.modality === activeType.value))
const availableTasks = computed(() =>
  tasks.value.filter(
    (t) => t.status === 'completed' && t.task_type === activeType.value && (!selectedEval.value || (t.eval_names || []).includes(selectedEval.value))
  )
)

const diffThreshold = 0.2

async function onTypeChange() {
  selectedEval.value = ''
  selectedIds.value = []
  compareData.value = null
  await loadOptions()
}

async function loadOptions() {
  const [e, t] = await Promise.all([
    getEvals(),
    getTasks({ status: 'completed', task_type: activeType.value, page: 1, page_size: 200 })
  ])
  evals.value = Array.isArray(e) ? e : (e.items || [])
  const list = Array.isArray(t) ? t : (t.items || [])
  tasks.value = list
}

async function doCompare() {
  if (!selectedEval.value) return ElMessage.warning('请选择评测集')
  if (!selectedIds.value.length) return ElMessage.warning('请选择至少一个已完成任务')
  compareData.value = await compareTasks(selectedIds.value.join(','), selectedEval.value)
  await nextTick()
  renderAll()
}

function renderBar() {
  if (!barEl.value || !compareData.value) return
  const d = compareData.value
  barChart = barChart || echarts.init(barEl.value)
  if (barMode.value === 'overall') {
    barChart.setOption({
      tooltip: {
        trigger: 'axis',
        backgroundColor: 'rgba(255,255,255,0.96)',
        borderColor: '#e8eaef', borderWidth: 1,
        textStyle: { color: '#334155', fontSize: 12 },
        valueFormatter: (v) => (v != null ? (v * 100).toFixed(1) + '%' : '-')
      },
      grid: { left: 60, right: 20, top: 20, bottom: 40 },
      xAxis: { type: 'category', data: d.models, axisLabel: { color: '#64748b', fontSize: 11 } },
      yAxis: { type: 'value', max: 1, axisLabel: { formatter: (v) => (v * 100).toFixed(0) + '%', color: '#94a3b8', fontSize: 10 }, splitLine: { lineStyle: { color: '#f1f5f9', type: 'dashed' } } },
      series: [{
        type: 'bar', barMaxWidth: 48,
        data: d.models.map((m) => d.overall[m] ?? 0),
        itemStyle: { color: (p) => COLORS[p.dataIndex % COLORS.length], borderRadius: [6, 6, 0, 0] },
        label: { show: true, position: 'top', fontSize: 11, fontWeight: 600, color: '#64748b', formatter: (p) => (p.value * 100).toFixed(1) + '%' }
      }]
    }, true)
  } else {
    barChart.setOption({
      tooltip: {
        trigger: 'axis',
        backgroundColor: 'rgba(255,255,255,0.96)',
        borderColor: '#e8eaef', borderWidth: 1,
        textStyle: { color: '#334155', fontSize: 12 }
      },
      legend: { data: d.domains, bottom: 0, textStyle: { color: '#64748b', fontSize: 11 }, icon: 'roundRect', itemWidth: 10, itemHeight: 3 },
      grid: { left: 60, right: 20, top: 16, bottom: 40 },
      xAxis: { type: 'category', data: d.models, axisLabel: { color: '#64748b', fontSize: 11 } },
      yAxis: { type: 'value', max: 1, axisLabel: { formatter: (v) => (v * 100).toFixed(0) + '%', color: '#94a3b8', fontSize: 10 }, splitLine: { lineStyle: { color: '#f1f5f9', type: 'dashed' } } },
      series: d.domains.map((dm, i) => ({
        name: dm, type: 'bar', barMaxWidth: 30,
        data: d.models.map((m) => d.radar[dm]?.[m] ?? 0),
        itemStyle: { color: COLORS[i % COLORS.length], borderRadius: [4, 4, 0, 0] }
      }))
    }, true)
  }
}

function renderRadar() {
  if (!radarEl.value || !compareData.value) return
  const d = compareData.value
  if (!d.domains.length) return
  radarChart = radarChart || echarts.init(radarEl.value)
  const max = Math.max(1, ...d.models.map((m) => d.overall[m] ?? 0))
  radarChart.setOption({
    tooltip: {},
    legend: { data: d.models, bottom: 0, textStyle: { color: '#64748b', fontSize: 11 }, icon: 'circle', itemWidth: 8, itemHeight: 8 },
    radar: {
      indicator: d.domains.map((x) => ({ name: x, max })),
      shape: 'circle',
      splitNumber: 4,
      axisName: { color: '#64748b', fontSize: 11 },
      splitLine: { lineStyle: { color: '#f1f5f9' } },
      splitArea: { areaStyle: { color: ['transparent', 'rgba(99,102,241,0.02)'] } }
    },
    series: [{
      type: 'radar',
      data: d.models.map((m, i) => ({
        name: m,
        value: d.domains.map((x) => d.radar[x]?.[m] ?? 0),
        lineStyle: { width: 2 },
        areaStyle: { color: COLORS[i % COLORS.length] + '18' }
      }))
    }],
    color: COLORS
  }, true)
}

function renderPerf() {
  if (!perfEl.value || !compareData.value) return
  const d = compareData.value
  perfChart = perfChart || echarts.init(perfEl.value)
  perfChart.setOption({
    tooltip: {
      trigger: 'axis',
      backgroundColor: 'rgba(255,255,255,0.96)',
      borderColor: '#e8eaef', borderWidth: 1,
      textStyle: { color: '#334155', fontSize: 12 },
      valueFormatter: (v) => (v != null ? (v * 100).toFixed(1) + '%' : '-')
    },
    grid: { left: 60, right: 20, top: 20, bottom: 40 },
    xAxis: { type: 'category', data: d.models, axisLabel: { color: '#64748b', fontSize: 11 } },
    yAxis: { type: 'value', max: 1, axisLabel: { formatter: (v) => (v * 100).toFixed(0) + '%', color: '#94a3b8', fontSize: 10 }, splitLine: { lineStyle: { color: '#f1f5f9', type: 'dashed' } } },
    series: [{
      type: 'bar', barMaxWidth: 48,
      data: d.models.map((m) => d.success_rate[m] ?? 0),
      itemStyle: { color: (p) => COLORS[p.dataIndex % COLORS.length], borderRadius: [6, 6, 0, 0] },
      label: { show: true, position: 'top', fontSize: 11, fontWeight: 600, color: '#64748b', formatter: (p) => (p.value * 100).toFixed(1) + '%' }
    }]
  }, true)
}

function renderAll() {
  renderBar()
  renderRadar()
  renderPerf()
}

const detailRows = computed(() => {
  const d = compareData.value
  if (!d) return []
  return d.domains.map((dm) => {
    const values = d.models.map((m) => d.radar[dm]?.[m])
    const valid = values.filter((v) => v != null)
    const max = valid.length ? Math.max(...valid) : null
    const min = valid.length ? Math.min(...valid) : null
    const diff = valid.length ? (max - min) : 0
    return { domain: dm, max, diff, values: Object.fromEntries(d.models.map((m, i) => [m, values[i]])) }
  })
})

function scoreClass(v) {
  if (v == null) return ''
  if (v >= 0.9) return 'high'
  if (v >= 0.7) return 'mid'
  return 'low'
}

function fmtScore(v) {
  if (v == null) return '-'
  return (v * 100).toFixed(1) + '%'
}

const onResize = () => { barChart && barChart.resize(); radarChart && radarChart.resize(); perfChart && perfChart.resize() }

onMounted(() => { loadOptions(); window.addEventListener('resize', onResize) })
onBeforeUnmount(() => {
  window.removeEventListener('resize', onResize)
  barChart && barChart.dispose(); radarChart && radarChart.dispose(); perfChart && perfChart.dispose()
})
</script>

<template>
  <div class="compare-page">
    <!-- 页面头部 -->
    <div class="page-header">
      <div class="header-icon brand-gradient">
        <el-icon><DataAnalysis /></el-icon>
      </div>
      <h2 class="header-title">结果分析</h2>
      <span class="header-sep"></span>
      <p class="header-desc">多模型横向对比，可视化评测结果差异</p>
    </div>

    <!-- 选择面板 -->
    <div class="section-card select-panel">
      <div class="sc-header">
        <span class="sc-bar"></span>
        <span class="sc-title">选择对比条件</span>
      </div>

      <!-- 类型 chip -->
      <div class="select-row">
        <span class="select-label">评测类型</span>
        <div class="chip-group">
          <div
            v-for="t in MODEL_TYPES"
            :key="t.value"
            class="type-chip"
            :class="{ active: activeType === t.value }"
            @click="activeType = t.value; onTypeChange()"
          >
            {{ t.label }}
          </div>
        </div>
      </div>

      <!-- 评测集 + 任务选择 -->
      <div class="select-row">
        <span class="select-label">评测集</span>
        <el-select v-model="selectedEval" placeholder="选择评测集" clearable class="eval-select" @change="selectedIds = []">
          <el-option v-for="e in availableEvals" :key="e.eval_tag" :label="e.eval_name || e.eval_tag" :value="e.eval_tag" />
        </el-select>
      </div>
      <div class="select-row">
        <span class="select-label">评测任务</span>
        <el-select v-model="selectedIds" multiple filterable placeholder="选择已完成的任务（可多选）" class="task-select">
          <el-option v-for="t in availableTasks" :key="t.id" :label="`#${t.id} ${t.task_name}（${(t.model_names || []).join('、')}）`" :value="t.id" />
        </el-select>
      </div>

      <div class="select-actions">
        <el-button type="primary" class="brand-gradient compare-btn" @click="doCompare" :disabled="!selectedEval || !selectedIds.length">
          <el-icon style="margin-right: 6px"><DataAnalysis /></el-icon>开始对比
        </el-button>
      </div>
    </div>

    <!-- 对比结果 -->
    <template v-if="compareData">
      <!-- 图表行 1: 得分 + 雷达 -->
      <div class="chart-row-2">
        <div class="section-card chart-card">
          <div class="sc-header">
            <span class="sc-bar"></span>
            <span class="sc-title">得分对比</span>
            <div class="mode-switch">
              <span class="mode-btn" :class="{ active: barMode === 'overall' }" @click="barMode = 'overall'; renderBar()">总体</span>
              <span class="mode-btn" :class="{ active: barMode === 'domain' }" @click="barMode = 'domain'; renderBar()">按子类</span>
            </div>
          </div>
          <div ref="barEl" class="chart-body"></div>
        </div>
        <div class="section-card chart-card">
          <div class="sc-header">
            <span class="sc-bar"></span>
            <span class="sc-title">能力雷达图</span>
          </div>
          <div ref="radarEl" class="chart-body"></div>
        </div>
      </div>

      <!-- 性能对比 -->
      <div class="section-card chart-card">
        <div class="sc-header">
          <span class="sc-bar"></span>
          <span class="sc-title">性能对比（成功率）</span>
        </div>
        <div ref="perfEl" class="chart-body chart-short"></div>
      </div>

      <!-- 明细表 -->
      <div class="section-card">
        <div class="sc-header">
          <span class="sc-bar"></span>
          <span class="sc-title">明细对比</span>
          <span class="sc-hint">子类 × 模型 · 标注最优值</span>
        </div>
        <el-table :data="detailRows" size="small" class="detail-table">
          <el-table-column prop="domain" label="子类" width="160" fixed>
            <template #default="{ row }">
              <span class="domain-name">{{ row.domain }}</span>
            </template>
          </el-table-column>
          <el-table-column v-for="m in compareData.models" :key="m" :label="m" min-width="120">
            <template #default="{ row }">
              <span class="score-cell" :class="scoreClass(row.values[m])">
                {{ fmtScore(row.values[m]) }}
                <span v-if="row.max != null && row.values[m] === row.max" class="best-badge">最优</span>
              </span>
            </template>
          </el-table-column>
          <el-table-column label="差异" width="100" fixed="right">
            <template #default="{ row }">
              <span class="diff-cell" :class="{ 'diff-high': row.diff > diffThreshold }">
                {{ (row.diff * 100).toFixed(1) }}%
              </span>
            </template>
          </el-table-column>
        </el-table>
      </div>
    </template>

    <!-- 空状态 -->
    <div v-else class="section-card empty-card">
      <el-empty description="选择评测集与任务后点击「开始对比」查看多模型分析结果">
        <template #image>
          <el-icon :size="48" color="var(--text-placeholder)"><DataAnalysis /></el-icon>
        </template>
      </el-empty>
    </div>
  </div>
</template>

<style scoped>
/* ---- 页面头部 ---- */
.page-header {
  margin-bottom: 14px;
}

/* ---- 通用卡片 ---- */
.section-card {
  background: var(--bg-color);
  border: 1px solid var(--border-color);
  border-radius: 12px;
  padding: 18px 20px;
  margin-bottom: 12px;
}
.sc-header {
  display: flex;
  align-items: center;
  margin-bottom: 14px;
}
.sc-bar {
  width: 3px;
  height: 14px;
  border-radius: 2px;
  margin-right: 8px;
  background: var(--primary-color);
}
.sc-title {
  font-size: 14px;
  font-weight: 700;
  color: var(--text-primary);
}
.sc-hint {
  margin-left: 8px;
  font-size: 11px;
  color: var(--text-placeholder);
}

/* ---- 选择面板 ---- */
.select-panel {
  margin-bottom: 16px;
}
.select-row {
  display: flex;
  align-items: center;
  gap: 12px;
  margin-bottom: 12px;
}
.select-label {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-secondary);
  width: 72px;
  flex-shrink: 0;
}
.chip-group {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.type-chip {
  padding: 5px 16px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 500;
  color: var(--text-regular);
  background: var(--bg-page);
  border: 1px solid transparent;
  cursor: pointer;
  transition: all 0.2s ease;
  user-select: none;
}
.type-chip:hover {
  background: var(--primary-light);
  color: var(--primary-color);
}
.type-chip.active {
  background: var(--primary-light);
  color: var(--primary-color);
  border-color: #c7d2fe;
  font-weight: 600;
  box-shadow: 0 2px 6px rgba(99, 102, 241, 0.1);
}
.eval-select {
  width: 320px;
}
.task-select {
  width: 520px;
  max-width: calc(100% - 84px);
}
.select-actions {
  display: flex;
  justify-content: flex-end;
  padding-top: 4px;
}
.compare-btn {
  height: 36px;
  padding: 0 24px;
  font-weight: 600;
  border-radius: 8px;
  box-shadow: var(--shadow-brand);
}

/* ---- 图表行 ---- */
.chart-row-2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-bottom: 0;
}
.chart-card .sc-header {
  margin-bottom: 8px;
}
.chart-body {
  height: 300px;
}
.chart-short {
  height: 220px;
}

/* ---- 模式切换 ---- */
.mode-switch {
  margin-left: auto;
  display: flex;
  background: var(--bg-page);
  border-radius: 6px;
  padding: 2px;
  gap: 2px;
}
.mode-btn {
  padding: 3px 12px;
  border-radius: 5px;
  font-size: 12px;
  font-weight: 500;
  color: var(--text-secondary);
  cursor: pointer;
  transition: all 0.2s ease;
}
.mode-btn:hover {
  color: var(--primary-color);
}
.mode-btn.active {
  background: var(--bg-color);
  color: var(--primary-color);
  font-weight: 600;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
}

/* ---- 明细表 ---- */
.detail-table {
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--border-color);
}
.domain-name {
  font-weight: 600;
  color: var(--text-primary);
  font-size: 13px;
}
.score-cell {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-variant-numeric: tabular-nums;
  font-size: 13px;
  font-weight: 600;
}
.score-cell.high { color: #10b981; }
.score-cell.mid { color: #f59e0b; }
.score-cell.low { color: #ef4444; }
.best-badge {
  font-size: 10px;
  font-weight: 600;
  padding: 1px 6px;
  border-radius: 4px;
  background: #ecfdf5;
  color: #10b981;
}
html.dark .best-badge {
  background: rgba(16, 185, 129, 0.1);
}
.diff-cell {
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
}
.diff-cell.diff-high {
  color: #ef4444;
}

/* ---- 空状态 ---- */
.empty-card {
  min-height: 240px;
  display: flex;
  align-items: center;
  justify-content: center;
}

/* ---- 表格行 hover ---- */
:deep(.el-table__row:hover > td) {
  background: var(--bg-page) !important;
}

/* ---- 响应式 ---- */
@media (max-width: 1200px) {
  .chart-row-2 { grid-template-columns: 1fr; }
  .task-select { width: 100%; max-width: 100%; }
}
@media (max-width: 768px) {
  .select-row { flex-direction: column; align-items: stretch; gap: 6px; }
  .select-label { width: auto; }
  .eval-select { width: 100%; }
}
</style>
