<script setup>
import { computed, onMounted, reactive, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { getModels, getEvals, createTask } from '../../api'
import { TASK_TYPES } from '../../utils/meta'
import LLMTaskForm from './forms/LLMTaskForm.vue'
import VLMTaskForm from './forms/VLMTaskForm.vue'
import ASRTaskForm from './forms/ASRTaskForm.vue'
import AgentTaskForm from './forms/AgentTaskForm.vue'
import SimulationTaskForm from './forms/SimulationTaskForm.vue'
import HumanEvalForm from './forms/HumanEvalForm.vue'

const router = useRouter()

const step = ref(0)
const selectedType = ref('')

// 策略模式：按类型分发到独立表单组件，新增类型只需加组件并在此登记。
const formComponents = {
  llm: LLMTaskForm,
  vlm: VLMTaskForm,
  asr: ASRTaskForm,
  agent: AgentTaskForm,
  simulation: SimulationTaskForm,
  human_eval: HumanEvalForm
}

const form = reactive({
  task_name: '',
  project_name: '',
  model_names: [],
  eval_names: [],
  n_threads: 1,
  options: { n_repeats: 1, debug_mode: false }
})

const models = ref([])
const evals = ref([])
const submitting = ref(false)

const isHuman = computed(() => selectedType.value === 'human_eval')
const currentTypeLabel = computed(() => TASK_TYPES.find((t) => t.value === selectedType.value)?.label || selectedType.value)
const currentTypeMeta = computed(() => TASK_TYPES.find((t) => t.value === selectedType.value) || {})

async function load() {
  models.value = await getModels()
  evals.value = await getEvals()
}

function resetForm(type) {
  form.task_name = ''
  form.project_name = ''
  form.model_names = []
  form.eval_names = []
  form.n_threads = 1
  form.options = { n_repeats: 1, debug_mode: false }
  if (type === 'simulation') form.options.scenario = ''
  if (type === 'human_eval') form.options.notes = ''
}

function chooseType(t) {
  selectedType.value = t.value
  resetForm(t.value)
  // 人工评测走单页直接创建，跳过向导
  step.value = t.value === 'human_eval' ? -1 : 1
}

function validate() {
  if (!form.task_name) return '请输入任务名称'
  if (selectedType.value !== 'simulation' && !form.model_names.length) return '请选择至少一个模型'
  if (selectedType.value === 'human_eval' && !form.eval_names.length) return '请选择至少一个评测集'
  if (['llm', 'vlm', 'asr', 'agent'].includes(selectedType.value) && !form.eval_names.length) return '请选择至少一个评测集'
  return null
}

function next() {
  const err = validate()
  if (err) return ElMessage.warning(err)
  step.value = 2
}

async function submit() {
  const err = validate()
  if (err) return ElMessage.warning(err)
  submitting.value = true
  try {
    const task = await createTask({ ...form, task_type: selectedType.value, run_immediately: true })
    // 裁判模型为系统配置：仅当所选评测集需要裁判、且未配置/不可用时，任务不会自动启动
    if (task?.status !== 'running') {
      ElMessage.warning('任务已创建，但未自动启动（所选评测集需要裁判但未配置/不可用，或已达并发上限），请在任务列表中查看')
    } else {
      ElMessage.success('任务创建成功')
    }
    router.push('/tasks')
  } finally {
    submitting.value = false
  }
}

onMounted(load)
</script>

<template>
  <div class="task-create-page">
    <!-- 页面头部 -->
    <div class="page-header">
      <div class="header-icon brand-gradient">
        <el-icon><Plus /></el-icon>
      </div>
      <h2 class="header-title">创建评测任务</h2>
      <span class="header-sep"></span>
      <p class="header-desc">选择评测类型，配置参数，一键启动模型评测</p>
    </div>

    <el-card shadow="never" class="create-card">
      <!-- 步骤 0：类型卡片墙 -->
      <div v-if="step === 0" class="type-select-section">
        <h3 class="section-title">
          <span class="gradient-bar"></span>
          选择评测类型
        </h3>
        <div class="type-wall">
          <div
            v-for="t in TASK_TYPES"
            :key="t.value"
            class="type-card"
            :class="{ active: selectedType === t.value }"
            :style="{
              '--card-color': t.color,
              '--card-bg': t.activeBg,
              '--card-border': t.activeBorder,
              '--card-text': t.activeText
            }"
            @click="chooseType(t)"
          >
            <div class="type-card-inner">
              <div class="type-icon-wrap">
                <el-icon class="type-icon"><component :is="t.icon" /></el-icon>
              </div>
              <div class="type-name">{{ t.label }}</div>
              <div class="type-desc">{{ t.desc }}</div>
              <div class="type-arrow">
                <el-icon><ArrowRight /></el-icon>
              </div>
            </div>
            <div v-if="selectedType === t.value" class="type-check">
              <el-icon><Check /></el-icon>
            </div>
          </div>
        </div>
      </div>

      <!-- 人工评测：单页直接创建 -->
      <div v-else-if="step === -1" class="human-eval-section">
        <div class="section-header">
          <div class="section-header-left">
            <div class="type-badge-sm" :style="{ '--badge-color': currentTypeMeta.color, '--badge-bg': currentTypeMeta.activeBg }">
              <el-icon><component :is="currentTypeMeta.icon" /></el-icon>
              {{ currentTypeLabel }}
            </div>
            <h3 class="section-title-inline">人工评测（直接创建）</h3>
          </div>
        </div>
        <HumanEvalForm v-model="form" :models="models" :evals="evals" />
        <div class="actions">
          <el-button @click="step = 0">
            <el-icon style="margin-right: 4px"><ArrowLeft /></el-icon>返回选择类型
          </el-button>
          <el-button type="primary" class="brand-gradient submit-btn" :loading="submitting" @click="submit">
            确认创建
          </el-button>
        </div>
      </div>

      <!-- 两步向导 -->
      <template v-else>
        <div class="wizard-header">
          <div class="wizard-title-row">
            <div class="wizard-type-badge" :style="{ '--badge-color': currentTypeMeta.color, '--badge-bg': currentTypeMeta.activeBg }">
              <el-icon><component :is="currentTypeMeta.icon" /></el-icon>
              {{ currentTypeLabel }}
            </div>
            <h3 class="section-title-inline">{{ step === 1 ? '配置参数' : '确认创建' }}</h3>
          </div>
          <el-button text size="small" @click="step = 0">
            <el-icon style="margin-right: 4px"><RefreshLeft /></el-icon>重新选择类型
          </el-button>
        </div>

        <!-- 步骤 1：策略模式动态渲染表单 -->
        <div v-if="step === 1" class="step-body fade-in">
          <component :is="formComponents[selectedType]" v-model="form" :models="models" :evals="evals" />
        </div>

        <!-- 步骤 2：确认 -->
        <div v-else-if="step === 2" class="step-body fade-in">
          <div class="confirm-grid">
            <div class="confirm-item">
              <span class="confirm-label">类型</span>
              <div class="confirm-value">
                <div class="type-badge-sm" :style="{ '--badge-color': currentTypeMeta.color, '--badge-bg': currentTypeMeta.activeBg }">
                  <el-icon v-if="currentTypeMeta.icon"><component :is="currentTypeMeta.icon" /></el-icon>
                  {{ currentTypeLabel }}
                </div>
              </div>
            </div>
            <div class="confirm-item">
              <span class="confirm-label">任务名</span>
              <span class="confirm-value text-value">{{ form.task_name || '-' }}</span>
            </div>
            <div class="confirm-item">
              <span class="confirm-label">模型</span>
              <div class="confirm-value">
                <el-tag v-for="m in form.model_names" :key="m" size="small" effect="plain" class="confirm-tag">{{ m }}</el-tag>
                <span v-if="!form.model_names.length" class="text-muted">-</span>
              </div>
            </div>
            <div class="confirm-item" v-if="['llm', 'vlm', 'asr', 'agent', 'human_eval'].includes(selectedType)">
              <span class="confirm-label">评测集</span>
              <div class="confirm-value">
                <el-tag v-for="e in form.eval_names" :key="e" size="small" effect="plain" class="confirm-tag">{{ e }}</el-tag>
                <span v-if="!form.eval_names.length" class="text-muted">-</span>
              </div>
            </div>
            <div class="confirm-item" v-if="selectedType === 'simulation'">
              <span class="confirm-label">仿真场景</span>
              <span class="confirm-value text-value">{{ form.options.scenario || '-' }}</span>
            </div>
            <div class="confirm-item">
              <span class="confirm-label">并发数</span>
              <span class="confirm-value text-value tabular-nums">{{ form.n_threads }}</span>
            </div>
          </div>
        </div>

        <div class="actions">
          <el-button v-if="step > 1" @click="step--">
            <el-icon style="margin-right: 4px"><ArrowLeft /></el-icon>上一步
          </el-button>
          <el-button v-if="step === 1" type="primary" class="brand-gradient submit-btn" @click="next">
            下一步<el-icon style="margin-left: 4px"><ArrowRight /></el-icon>
          </el-button>
          <el-button v-if="step === 2" type="primary" class="brand-gradient submit-btn" :loading="submitting" @click="submit">
            确认创建
          </el-button>
        </div>
      </template>
    </el-card>
  </div>
</template>

<style scoped>
/* ---- 页面头部 ---- */
.page-header {
  margin-bottom: 14px;
}

/* ---- 卡片 ---- */
.create-card {
  border-radius: var(--radius-lg);
}

/* ---- 区域标题 ---- */
.section-title {
  display: flex;
  align-items: center;
  margin: 0 0 20px;
  font-size: 16px;
  font-weight: 700;
  color: var(--text-primary);
}
.gradient-bar {
  display: inline-block;
  width: 4px;
  height: 16px;
  border-radius: 2px;
  margin-right: 10px;
  background: var(--brand-gradient);
}
.section-title-inline {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  color: var(--text-primary);
}

/* ---- 类型卡片墙 ---- */
.type-wall {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 16px;
}
.type-card {
  position: relative;
  padding: 28px 20px;
  border: 2px solid var(--border-color);
  border-radius: 16px;
  cursor: pointer;
  transition: all 0.25s cubic-bezier(0.25, 1, 0.5, 1);
  text-align: center;
  overflow: hidden;
  background: var(--bg-color);
}
.type-card::before {
  content: '';
  position: absolute;
  inset: 0;
  background: linear-gradient(135deg, var(--card-bg), transparent 60%);
  opacity: 0;
  transition: opacity 0.25s ease;
  pointer-events: none;
}
.type-card:hover {
  border-color: var(--card-border);
  transform: translateY(-6px);
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.08), 0 0 0 1px var(--card-border);
}
.type-card:hover::before {
  opacity: 1;
}
.type-card.active {
  border-color: var(--card-color);
  background: var(--card-bg);
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.06), 0 0 0 2px var(--card-color);
}
.type-card.active::before {
  opacity: 1;
}
.type-card-inner {
  position: relative;
}
.type-icon-wrap {
  width: 56px;
  height: 56px;
  margin: 0 auto 14px;
  border-radius: 16px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: var(--card-bg);
  border: 1px solid var(--card-border);
  transition: all 0.25s ease;
}
.type-card:hover .type-icon-wrap {
  transform: scale(1.08);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
}
.type-card.active .type-icon-wrap {
  background: var(--card-color);
  border-color: var(--card-color);
}
.type-icon {
  font-size: 26px;
  color: var(--card-color);
  transition: color 0.25s ease;
}
.type-card.active .type-icon {
  color: #fff;
}
.type-name {
  font-size: 16px;
  font-weight: 700;
  color: var(--text-primary);
}
.type-card.active .type-name {
  color: var(--card-text);
}
.type-desc {
  margin-top: 6px;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.5;
}
.type-arrow {
  margin-top: 14px;
  display: flex;
  justify-content: center;
  font-size: 14px;
  color: var(--text-placeholder);
  opacity: 0;
  transform: translateX(-4px);
  transition: all 0.25s ease;
}
.type-card:hover .type-arrow {
  opacity: 1;
  transform: translateX(0);
  color: var(--card-color);
}
.type-check {
  position: absolute;
  top: 10px;
  right: 10px;
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: var(--card-color);
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  font-size: 13px;
  animation: checkPop 0.25s ease;
}
@keyframes checkPop {
  0% { transform: scale(0); }
  60% { transform: scale(1.15); }
  100% { transform: scale(1); }
}

/* ---- 类型小徽章 ---- */
.type-badge-sm {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 600;
  color: var(--badge-color);
  background: var(--badge-bg);
}
.wizard-type-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 12px;
  border-radius: 8px;
  font-size: 13px;
  font-weight: 600;
  color: var(--badge-color);
  background: var(--badge-bg);
}

/* ---- 区域头部 ---- */
.section-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 20px;
}
.section-header-left {
  display: flex;
  align-items: center;
  gap: 10px;
}

/* ---- 向导头部 ---- */
.wizard-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 24px;
}
.wizard-title-row {
  display: flex;
  align-items: center;
  gap: 10px;
}

/* ---- 步骤体 ---- */
.step-body {
  min-height: 300px;
}

/* ---- 确认网格 ---- */
.confirm-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 1px;
  background: var(--border-color);
  border-radius: var(--radius-lg);
  overflow: hidden;
  border: 1px solid var(--border-color);
}
.confirm-item {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 16px 20px;
  background: var(--bg-color);
}
.confirm-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
  text-transform: uppercase;
  letter-spacing: 0.3px;
}
.confirm-value {
  font-size: 14px;
  color: var(--text-primary);
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.text-value {
  font-weight: 500;
}
.text-muted {
  color: var(--text-placeholder);
  font-size: 13px;
}
.confirm-tag {
  border-radius: 4px;
}

/* ---- 操作按钮 ---- */
.actions {
  margin-top: 28px;
  display: flex;
  justify-content: center;
  gap: 10px;
}
.submit-btn {
  padding: 0 24px;
  height: 36px;
  font-weight: 500;
  border-radius: var(--radius-sm);
  box-shadow: var(--shadow-brand);
}

@media (max-width: 600px) {
  .confirm-grid { grid-template-columns: 1fr; }
}
</style>
