
import axios from 'axios'


const API = axios.create({
  baseURL: 'http://127.0.0.1:8004',
  timeout: 15000,
  headers: { 'Content-Type': 'application/json' },
})

export const checkApiHealth = async () => {
  const response = await API.get('/health')
  return response.data
}

export const testPayload = {
  telemetry: {
    inventory: {
      avg_latency_s: 0.0014,
      error_count: 29.45,
      error_ratio: 0.4835,
      http_request_count: 60.91,
      request_count: 60.89,
    },
    order: {
      avg_latency_s: 0.1782,
      error_count: 29,
      error_ratio: 0.4833,
      http_request_count: 60,
      request_count: 60,
    },
    payment: {
      avg_latency_s: 0.3273,
      error_count: 0,
      error_ratio: 0,
      http_request_count: 32.7,
      request_count: 32.7,
    },
  },
  request_outcomes: {
    order: {
      attempted: 60,
      responses_received: 60,
      http_2xx: 31,
      http_5xx: 29,
      http_status_codes: { 200: 31, 502: 29 },
      downstream_outcomes: {
        inventory: {
          attempted: 60,
          responses_received: 60,
          http_2xx: 31,
          http_5xx: 29,
          http_status_codes: { 200: 31, 503: 29 },
        },
      },
    },
  },
}

export const runRcaAnalysis = async (payload = testPayload) => {
  const response = await API.post('/predict', payload)
  return response.data
}

export default API


export const getLatestTrial = async () => {
  const response = await API.get('/trials/latest')
  return response.data
}
