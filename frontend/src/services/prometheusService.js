import axios from 'axios'

const prometheus = axios.create({
  baseURL: '/prometheus/api/v1',
  timeout: 5000,
})

export const PROMQL = {
  throughput: `
    sum by (job) (
      rate(http_requests_total{handler!="/metrics",handler!="/health"}[5m])
    )
  `,
  errorRate: `
    100 *
    sum by (job) (
      rate(http_requests_total{handler!="/metrics",handler!="/health",status=~"5.."}[5m])
    )
    /
    clamp_min(
      sum by (job) (
        rate(http_requests_total{handler!="/metrics",handler!="/health"}[5m])
      ),
      0.000001
    )
  `,
  p95Latency: `
    histogram_quantile(
      0.95,
      sum by (le, job) (
        rate(http_request_duration_seconds_bucket{handler!="/metrics",handler!="/health"}[5m])
      )
    )
  `,
  downstreamFailures: `
    sum by (service, outcome) (
      rate(downstream_requests_total{outcome!="success"}[5m])
    )
  `,
  cpuUsage: `
    sum by (job) (rate(process_cpu_seconds_total[5m]))
  `,
  memoryUsage: `
    process_resident_memory_bytes
  `,
}

export async function queryPrometheus(query) {
  const response = await prometheus.get('/query', {
    params: { query },
  })

  if (response.data.status !== 'success') {
    throw new Error('Prometheus query failed')
  }

  return response.data.data.result
}

export async function queryPrometheusRange(query, start, end, step = '15s') {
  const response = await prometheus.get('/query_range', {
    params: { query, start, end, step },
  })

  if (response.data.status !== 'success') {
    throw new Error('Prometheus range query failed')
  }

  return response.data.data.result
}

export async function getPrometheusTargets() {
  const response = await prometheus.get('/targets')
  return response.data.data.activeTargets
}

export async function getDashboardMetrics() {
  const entries = await Promise.all(
    Object.entries(PROMQL).map(async ([key, query]) => {
      const result = await queryPrometheus(query)
      return [key, result]
    })
  )

  const targets = await getPrometheusTargets()

  return {
    metrics: Object.fromEntries(entries),
    targets,
    timestamp: new Date().toISOString(),
  }
}
