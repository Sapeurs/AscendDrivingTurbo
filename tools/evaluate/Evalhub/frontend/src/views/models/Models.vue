<script setup>
import { computed, onActivated, onMounted, reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useModelStore } from '../../stores/model'
import { updateModel, deleteModel } from '../../api'
import { MODEL_TYPES } from '../../utils/meta'

defineOptions({ name: 'Models' })

const route = useRoute()
const router = useRouter()
const store = useModelStore()

const isEmbed = computed(() => route.query.embed === '1' || !!route.meta.embed)

const TYPE_CHIPS = [{ value: 'all', label: '全部' }, ...MODEL_TYPES]

const dialogVisible = ref(false)
const editing = ref(false)
const formRef = ref()
// 会话内缓存的连接错误原因（后端未持久化 last_error），用于「未连接」悬浮提示。
const verifyErrors = reactive({})

const emptyForm = () => ({
  model_tag: '',
  model_name: '',
  model_type: 'llm',
  api_url: '',
  api_key: '',
  config: { temperature: 0.7, top_k: 40, top_p: 0.9, max_tokens: 2048, retries: 3, timeout: 60, thinking_mode: false }
})
const form = reactive(emptyForm())

const rules = {
  model_tag: [{ required: true, message: '请输入模型标识', trigger: 'blur' }],
  model_name: [{ required: true, message: '请输入模型名称', trigger: 'blur' }],
  api_url: [{ required: true, message: '请输入 API 地址', trigger: 'blur' }]
}

function selectType(v) {
  store.filter = v
}

function openCreate() {
  editing.value = false
  Object.assign(form, emptyForm())
  dialogVisible.value = true
}

function openEdit(row) {
  editing.value = true
  Object.assign(form, {
    model_tag: row.model_tag,
    model_name: row.model_name,
    model_type: row.model_type,
    api_url: row.api_url,
    api_key: row.api_key,
    config: { ...emptyForm().config, ...(row.config || {}) }
  })
  dialogVisible.value = true
}

function save() {
  formRef.value.validate(async (valid) => {
    if (!valid) return
    try {
      await store.save({ ...form })
      ElMessage.success('已保存')
      dialogVisible.value = false
      store.fetch()
    } catch (_) {
      /* 错误已由拦截器统一提示 */
    }
  })
}

async function copyUrl(url) {
  try {
    await navigator.clipboard.writeText(url)
    ElMessage.success('已复制')
  } catch {
    ElMessage.warning('复制失败，请手动复制')
  }
}

async function onVerify(row) {
  try {
    const data = await store.verify(row.model_tag)
    if (data && data.is_connected) {
      delete verifyErrors[row.model_tag]
      ElMessage.success('连接成功')
    } else {
      verifyErrors[row.model_tag] = '服务返回异常状态'
      ElMessage.error('连接失败')
    }
  } catch (e) {
    verifyErrors[row.model_tag] = e.message || '校验失败'
  }
  store.fetch()
}

async function onThinkingToggle(row, val) {
  await updateModel(row.model_tag, { config: { ...(row.config || {}), thinking_mode: val } })
  ElMessage.success(val ? '已开启思考模式' : '已关闭思考模式')
  store.fetch()
}

async function onDelete(row) {
  await ElMessageBox.confirm(`确定删除模型「${row.model_tag}」？`, '删除确认', { type: 'warning' })
  await deleteModel(row.model_tag)
  ElMessage.success('已删除')
  store.fetch()
}

function quickEval(row) {
  router.push({ path: '/tasks/create', query: { model: row.model_tag } })
}

// 从任务创建页跳转过来时自动打开新增弹窗
function checkAutoCreate() {
  if (route.query.action === 'create') {
    openCreate()
    router.replace({ path: '/models' })
  }
}

onMounted(() => {
  store.fetch()
  checkAutoCreate()
})
onActivated(() => {
  store.fetch()
  checkAutoCreate()
})
</script>

<template>
  <div>
    <!-- 页面头部 -->
    <div class="page-header">
      <div class="header-icon brand-gradient">
        <el-icon><Cpu /></el-icon>
      </div>
      <h2 class="header-title">模型管理</h2>
      <span class="header-sep"></span>
      <p class="header-desc">配置评测模型的接入地址与采样参数</p>
    </div>

    <el-card shadow="never" class="models-card">
      <!-- chip 筛选 + 新增按钮 -->
      <div class="toolbar">
        <div class="chip-group">
          <el-check-tag
            v-for="t in TYPE_CHIPS"
            :key="t.value"
            :checked="store.filter === t.value"
            @change="selectType(t.value)"
          >
            {{ t.label }} <span class="count">{{ store.counts[t.value] ?? 0 }}</span>
          </el-check-tag>
        </div>
        <el-button type="primary" class="brand-gradient" @click="openCreate">新增模型</el-button>
      </div>

      <el-table :data="store.filtered" v-loading="store.loading" style="margin-top: 16px">
        <el-table-column label="模型标识" min-width="150">
          <template #default="{ row }">
            <el-link type="primary" @click="openEdit(row)">{{ row.model_tag }}</el-link>
          </template>
        </el-table-column>
        <el-table-column label="类型" width="90">
          <template #default="{ row }">{{ (row.model_type || '').toUpperCase() }}</template>
        </el-table-column>
        <el-table-column label="API 地址" min-width="220">
          <template #default="{ row }">
            <div class="api-cell">
              <span class="api-text">{{ row.api_url || '-' }}</span>
              <el-icon v-if="row.api_url" class="copy-btn" @click="copyUrl(row.api_url)">
                <CopyDocument />
              </el-icon>
            </div>
          </template>
        </el-table-column>
        <el-table-column label="最大 Token" width="110">
          <template #default="{ row }">{{ (row.config && row.config.max_tokens) ?? '-' }}</template>
        </el-table-column>
        <el-table-column label="思考模式" width="100">
          <template #default="{ row }">
            <el-switch :model-value="!!(row.config && row.config.thinking_mode)" @change="(v) => onThinkingToggle(row, v)" />
          </template>
        </el-table-column>
        <el-table-column label="连通性" width="110">
          <template #default="{ row }">
            <el-tooltip :disabled="row.is_connected" :content="verifyErrors[row.model_tag] || '尚未验证连接'">
              <el-tag :type="row.is_connected ? 'success' : 'info'">{{ row.is_connected ? '已连接' : '未连接' }}</el-tag>
            </el-tooltip>
          </template>
        </el-table-column>
        <el-table-column label="操作" :width="isEmbed ? 320 : 210" fixed="right">
          <template #default="{ row }">
            <el-button size="small" @click="onVerify(row)">验证</el-button>
            <el-button size="small" @click="openEdit(row)">编辑</el-button>
            <el-button v-if="isEmbed" size="small" type="primary" @click="quickEval(row)">快速评测</el-button>
            <el-button size="small" type="danger" @click="onDelete(row)">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <!-- 新增/编辑弹窗 -->
    <el-dialog v-model="dialogVisible" :title="editing ? '编辑模型' : '新增模型'" width="620px" destroy-on-close class="model-dialog">
      <el-form ref="formRef" :model="form" :rules="rules" label-width="100px" class="model-form" label-position="right">
        <!-- 基本信息区域 -->
        <div class="form-section">
          <div class="form-section-title">基本信息</div>
          <el-form-item label="模型标识" prop="model_tag">
            <el-input v-model="form.model_tag" :disabled="editing" placeholder="如 gpt-4o" />
          </el-form-item>
          <el-form-item label="模型名称" prop="model_name">
            <el-input v-model="form.model_name" placeholder="如 GPT-4o" />
          </el-form-item>
          <el-form-item label="类型" prop="model_type">
            <div class="type-picker">
              <div
                v-for="t in MODEL_TYPES"
                :key="t.value"
                class="type-picker-item"
                :class="{ active: form.model_type === t.value }"
                @click="form.model_type = t.value"
              >
                <span class="type-picker-label">{{ t.label }}</span>
              </div>
            </div>
          </el-form-item>
        </div>

        <!-- 接口配置区域 -->
        <div class="form-section">
          <div class="form-section-title">接口配置</div>
          <el-form-item label="API URL" prop="api_url">
            <el-input v-model="form.api_url" placeholder="http://host:port/v1">
              <template #prepend><el-icon><Link /></el-icon></template>
            </el-input>
          </el-form-item>
          <el-form-item label="API Key">
            <el-input v-model="form.api_key" type="password" show-password placeholder="Auth Token / API Key" />
          </el-form-item>
          <el-form-item label="思考模式">
            <el-switch v-model="form.config.thinking_mode" active-text="开启" inactive-text="关闭" />
          </el-form-item>
        </div>

        <!-- 采样参数区域 -->
        <div class="form-section">
          <div class="form-section-title">
            采样参数
            <span class="form-section-hint">可选，保持默认即可</span>
          </div>
          <div class="sampling-grid">
            <el-form-item label="温度" label-width="70px">
              <el-input-number v-model="form.config.temperature" :min="0" :max="2" :step="0.1" controls-position="right" class="full-width" />
            </el-form-item>
            <el-form-item label="Top-K" label-width="70px">
              <el-input-number v-model="form.config.top_k" :min="1" :max="100" controls-position="right" class="full-width" />
            </el-form-item>
            <el-form-item label="Top-P" label-width="70px">
              <el-input-number v-model="form.config.top_p" :min="0" :max="1" :step="0.05" controls-position="right" class="full-width" />
            </el-form-item>
            <el-form-item label="Max Token" label-width="70px">
              <el-input-number v-model="form.config.max_tokens" :min="1" :max="32768" controls-position="right" class="full-width" />
            </el-form-item>
            <el-form-item label="重试次数" label-width="70px">
              <el-input-number v-model="form.config.retries" :min="0" :max="10" controls-position="right" class="full-width" />
            </el-form-item>
            <el-form-item label="超时(秒)" label-width="70px">
              <el-input-number v-model="form.config.timeout" :min="1" :max="600" controls-position="right" class="full-width" />
            </el-form-item>
          </div>
        </div>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">取消</el-button>
        <el-button type="primary" class="brand-gradient" @click="save">保存</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
/* ---- 页面头部 ---- */
.page-header {
  margin-bottom: 14px;
}
.models-card {
  border-radius: var(--radius-lg);
}

.toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.chip-group {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.count {
  margin-left: 4px;
  color: var(--text-secondary);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
}
.api-cell {
  display: flex;
  align-items: center;
  gap: 6px;
}
.api-text {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
  font-size: 12px;
  color: var(--text-regular);
}
.copy-btn {
  cursor: pointer;
  color: var(--text-secondary);
  flex-shrink: 0;
  transition: color var(--transition-fast);
}
.copy-btn:hover {
  color: var(--primary-color);
}

/* ---- check-tag 细化 ---- */
:deep(.el-check-tag) {
  border-radius: var(--radius-sm);
  padding: 3px 10px;
  font-size: 13px;
  font-weight: 400;
  height: auto;
  border: 1px solid transparent;
}
:deep(.el-check-tag:hover) {
  background: var(--primary-light);
  color: var(--primary-color);
}
:deep(.el-check-tag.is-checked) {
  background: var(--primary-light);
  color: var(--primary-color);
  border-color: #c7d2fe;
  font-weight: 500;
}

/* ---- 表格行 hover ---- */
:deep(.el-table__row:hover > td) {
  background: var(--bg-page) !important;
}

/* ---- 模型弹窗 ---- */
.model-dialog :deep(.el-dialog__body) {
  padding: 0 24px 8px;
  max-height: 60vh;
  overflow-y: auto;
}
.model-dialog :deep(.el-dialog__header) {
  padding: 18px 24px;
}
.model-dialog :deep(.el-dialog__footer) {
  padding: 14px 24px 18px;
}

/* ---- 表单分区 ---- */
.form-section {
  padding: 8px 0 4px;
}
.form-section + .form-section {
  border-top: 1px solid var(--border-light);
  margin-top: 8px;
  padding-top: 14px;
}
.form-section-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 14px;
  font-weight: 600;
  color: var(--text-primary);
  margin-bottom: 12px;
}
.form-section-title::before {
  content: '';
  display: inline-block;
  width: 3px;
  height: 14px;
  border-radius: 2px;
  background: var(--brand-gradient);
}
.form-section-hint {
  font-size: 12px;
  font-weight: 400;
  color: var(--text-placeholder);
}

/* ---- 采样参数网格 ---- */
.sampling-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0 24px;
}
.full-width {
  width: 100%;
}

/* ---- 弹窗表单细化 ---- */
.model-form :deep(.el-form-item) {
  margin-bottom: 16px;
}
.model-form :deep(.el-form-item__label) {
  font-size: 13px;
  font-weight: 500;
  color: var(--text-regular);
}
.model-form :deep(.el-input-number) {
  width: 100%;
}

/* ---- 类型选择器 ---- */
.type-picker {
  display: flex;
  gap: 8px;
}
.type-picker-item {
  display: flex;
  align-items: center;
  justify-content: center;
  height: 34px;
  padding: 0 18px;
  border: 1.5px solid var(--border-color);
  border-radius: var(--radius-sm);
  cursor: pointer;
  transition: all 0.2s ease;
  user-select: none;
}
.type-picker-item:hover {
  border-color: var(--primary-color);
  color: var(--primary-color);
  background: var(--primary-light);
}
.type-picker-item.active {
  border-color: var(--primary-color);
  background: var(--brand-gradient);
}
.type-picker-item.active .type-picker-label {
  color: #fff;
  font-weight: 600;
}
.type-picker-label {
  font-size: 13px;
  font-weight: 500;
  color: var(--text-regular);
  transition: color 0.2s ease;
}
.type-picker-item:hover .type-picker-label {
  color: var(--primary-color);
}

@media (max-width: 500px) {
  .sampling-grid {
    grid-template-columns: 1fr;
  }
}
</style>