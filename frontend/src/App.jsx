import ReactMarkdown from 'react-markdown'
import LiveMonitoring from './LiveMonitoring'

import { useEffect, useState } from 'react'
import axios from 'axios'
import {
  Activity, LayoutDashboard, Network, BrainCircuit, Server,
  Settings, Bell, Search, CheckCircle2, AlertTriangle,
  Clock3, Zap, RefreshCw, ShieldCheck
} from 'lucide-react'
import { runRcaAnalysis, getLatestTrial } from './services/rcaService'
import './App.css'

const API = 'http://localhost:8004'

const causeLabels = {
  cause_inventory_error: 'Inventory Error',
  cause_inventory_intermittent_error: 'Inventory Intermittent Error',
  cause_inventory_latency: 'Inventory Latency',
  cause_payment_error: 'Payment Error',
  cause_payment_intermittent_error: 'Payment Intermittent Error',
  cause_payment_latency: 'Payment Latency',
}

function App() {
  const [apiStatus, setApiStatus] = useState('checking')
  const [lastChecked, setLastChecked] = useState('')
  const [active, setActive] = useState('Overview')

  const [analysis, setAnalysis] = useState(null)
  const [analysisLoading, setAnalysisLoading] = useState(false)
  const [analysisError, setAnalysisError] = useState('')

  const checkApi = async () => {
    setApiStatus('checking')

    try {
      const response = await axios.get(`${API}/health`, {
        timeout: 3000,
      })

      setApiStatus(
        response.data.status === 'healthy' ? 'online' : 'offline'
      )
    } catch {
      setApiStatus('offline')
    }

    setLastChecked(new Date().toLocaleTimeString())
  }

  const handleRunAnalysis = async () => {
    setAnalysisLoading(true)
    setAnalysisError('')

    try {
      const trial = await getLatestTrial()
      const result = await runRcaAnalysis({ ...trial.payload, trial: trial.trial })
      setAnalysis(result)
    } catch (error) {
      setAnalysisError(
        error.response?.data?.detail ||
        error.message ||
        'Unable to run RCA analysis'
      )
    } finally {
      setAnalysisLoading(false)
    }
  }

  useEffect(() => {
    let cancelled = false

    axios.get(`${API}/health`, { timeout: 3000 })
      .then((response) => {
        if (!cancelled) {
          setApiStatus(
            response.data.status === 'healthy' ? 'online' : 'offline'
          )
          setLastChecked(new Date().toLocaleTimeString())
        }
      })
      .catch(() => {
        if (!cancelled) {
          setApiStatus('offline')
          setLastChecked(new Date().toLocaleTimeString())
        }
      })

    return () => {
      cancelled = true
    }
  }, [])

  const predictions =
    analysis?.predictions?.cause_predictions || {}

  const detectedCauses =
    analysis?.predictions?.detected_causes || []

  const incompleteDiagnosis = (analysis?.predictions?.insufficient_evidence_causes || []).length > 0

  const telemetryQuality =
    analysis?.evidence?.telemetry_quality

  const explanation = analysis?.explanation

  return (
    <div className="app-shell">

      {/* SIDEBAR */}

      <aside className="sidebar">

        <div className="brand">
          <div className="brand-icon">
            <Activity size={22} />
          </div>

          <div>
            <h2>Microservice<span>RCA</span></h2>
            <p>INTELLIGENCE PLATFORM</p>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {[
            { name: 'Overview', icon: LayoutDashboard },
            { name: 'Services', icon: Server },
            { name: 'Dependencies', icon: Network },
            { name: 'AI Analysis', icon: BrainCircuit },
          ].map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-link ${active === name ? 'active' : ''}`}
              onClick={() => setActive(name)}
            >
              <Icon size={18} />
              {name}
              {name === 'AI Analysis' && (
                <span className="nav-dot" />
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">

          <div className="system-card">
            <div className="system-icon">
              <ShieldCheck size={19} />
            </div>

            <div>
              <strong>System monitoring</strong>
              <p>3 services configured</p>
            </div>
          </div>

          <button className="nav-link">
            <Settings size={18} /> Settings
          </button>

          <div className="profile">
            <div className="avatar">VR</div>
            <div>
              <strong>Developer</strong>
              <p>Administrator</p>
            </div>
          </div>

        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="main-content">

        {/* TOPBAR */}

        <header className="topbar">

          <div className="breadcrumb">
            Workspace <span>/</span> <strong>{active}</strong>
          </div>

          <div className="top-actions">

            <div className="api-indicator">
              <span className={`status-dot ${apiStatus}`} />

              API {
                apiStatus === 'checking'
                  ? 'Checking'
                  : apiStatus === 'online'
                    ? 'Connected'
                    : 'Offline'
              }
            </div>

            <button className="icon-button" aria-label="Search">
              <Search size={18} />
            </button>

            <button className="icon-button" aria-label="Notifications">
              <Bell size={18} />
            </button>

            <button
              className="refresh-button"
              onClick={checkApi}
            >
              <RefreshCw size={15} />
              Refresh API
            </button>

          </div>
        </header>

        <section className="page-content">

          {/* PAGE HEADING */}

          <div className="page-heading">

            <div>
              <div className="eyebrow">
                <span className="live-dot" />
                MICROSERVICE OBSERVABILITY
              </div>

              <h1>System Overview</h1>

              <p>
                Monitor service health, performance and AI-powered root cause analysis.
              </p>
            </div>

            <div className="updated-label">
              <Clock3 size={14} />
              Last API check: {lastChecked || 'Checking...'}
            </div>

          </div>

          <LiveMonitoring />

          {/* AI ROOT CAUSE ANALYSIS */}

          <div className="section-heading chart-heading">

            <div>
              <h3>AI Root Cause Analysis</h3>
              <p>Machine learning prediction from the backend API</p>
            </div>

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '12px',
              }}
            >

              <button
                className="refresh-button"
                onClick={handleRunAnalysis}
                disabled={analysisLoading || apiStatus !== 'online'}
              >
                <BrainCircuit size={15} />

                {analysisLoading
                  ? 'Analyzing...'
                  : 'Run AI Analysis'}
              </button>

              <span className="small-tag purple-tag">
                <BrainCircuit size={13} />
                ML ENGINE
              </span>

            </div>

          </div>

          {/* API ERROR */}

          {analysisError && (
            <div
              className="panel"
              style={{
                marginBottom: '16px',
                color: '#ff7777',
              }}
            >
              <strong>Analysis failed:</strong> {analysisError}
            </div>
          )}

          {/* ANALYSIS RESULTS */}

          <div className="analysis-grid">

            {/* DIAGNOSIS PANEL */}

            <div className="panel diagnosis-panel">

              <div className="diagnosis-title">

                <div className="diagnosis-icon">
                  <BrainCircuit size={21} />
                </div>

                <div>
                  <span className="diagnosis-label">
                    DETECTED ROOT CAUSE
                  </span>

                  <h2>
                    {!analysis
                      ? 'Run AI Analysis'
                      : detectedCauses.length > 0
                        ? detectedCauses
                            .map(cause => causeLabels[cause] || cause)
                            .join(', ')
                        : incompleteDiagnosis ? 'Diagnosis incomplete' : 'No Root Cause Detected'}
                  </h2>
                </div>

                {analysis && (
                  <span className="detected-pill">
                    <span />
                    {incompleteDiagnosis ? 'Insufficient evidence' : detectedCauses.length > 0
                      ? 'Detected'
                      : 'No Detection'}
                  </span>
                )}

              </div>

              {!analysis && (
                <p>
                  Run the AI analysis to retrieve actual ML predictions.
                </p>
              )}

              {analysis && (
                <>

                  <div className="evidence-text">
                    <strong>
                      Model: {analysis.predictions?.model_name || 'Unknown'}
                    </strong>

                    <p>
                      {detectedCauses.length > 0
                        ? `${detectedCauses.length} root cause(s) detected by the ML model.`
                        : 'No supported cause crossed its detection threshold.'}
                    </p>
                  </div>

                  {analysis.predictions?.insufficient_evidence_causes?.length > 0 && (
                    <div className="evidence-text" role="status">
                      <strong>Insufficient evidence — diagnosis incomplete</strong>
                      <p>{analysis.predictions.insufficient_evidence_causes
                        .map(cause => causeLabels[cause] || cause).join(', ')}</p>
                      <p>These causes are neither confirmed nor ruled out. Check downstream reachability and collect more observations.</p>
                    </div>
                  )}

                  {analysis.evaluation && (
                    <div className="evidence-text">
                      <strong>V4 Ground Truth Evaluation</strong>
                      <p>
                        Scenario: {analysis.trial?.scenario_name || 'Unknown'}
                        {' · '}
                        Trial: {analysis.trial?.trial_order ?? 'Unknown'}
                      </p>
                      <p>
                        Actual injected cause:{' '}
                        {analysis.evaluation.expected_causes.length > 0
                          ? analysis.evaluation.expected_causes
                              .map(cause => causeLabels[cause] || cause)
                              .join(', ')
                          : 'No fault injected (baseline)'}
                      </p>
                      <p>
                        Model prediction:{' '}
                        {analysis.evaluation.predicted_causes.length > 0
                          ? analysis.evaluation.predicted_causes
                              .map(cause => causeLabels[cause] || cause)
                              .join(', ')
                          : 'No supported cause detected'}
                      </p>
                      <p>
                        Detected-cause set match:{' '}
                        {analysis.evaluation.exact_match === null
                          ? 'Partial — unsupported injected cause'
                          : analysis.evaluation.exact_match
                            ? 'Yes'
                            : 'No'}
                      </p>
                      {incompleteDiagnosis && <p>Complete decision: No — some causes have insufficient evidence.</p>}
                      <div className="quality-list">
                        <div>
                          <span>True positives</span>
                          <strong>{analysis.evaluation.true_positives.length}</strong>
                        </div>
                        <div>
                          <span>False positives</span>
                          <strong>{analysis.evaluation.false_positives.length}</strong>
                        </div>
                        <div>
                          <span>False negatives</span>
                          <strong>{analysis.evaluation.false_negatives.length}</strong>
                        </div>
                      </div>
                    </div>
                  )}
                  <div className="evidence-text">
                    <strong>Individual Cause Predictions</strong>
                  </div>

                  <div className="quality-list">

                    {Object.entries(causeLabels).map(([key, label]) => {
                      const result = predictions[key]

                      if (!result) return null

                      return (
                        <div key={key}>
                          <span>{label}</span>

                          <strong>
                            {result.decision === 'insufficient_evidence'
                              ? 'Insufficient evidence'
                              : `${(result.probability * 100).toFixed(2)}% · Threshold ${(result.threshold * 100).toFixed(0)}% · ${result.detected ? 'Detected' : 'Not detected'}`}
                          </strong>
                        </div>
                      )
                    })}

                  </div>

                  <div className="evidence-text">

                    <strong>Evidence-grounded explanation</strong>

                    <div className="markdown-explanation">
                      <ReactMarkdown>
                        {explanation || 'No explanation returned by the API.'}
                      </ReactMarkdown>
                    </div>

                  </div>

                </>
              )}

            </div>

            {/* TELEMETRY QUALITY */}

            <div className="panel quality-panel">

              <div className="panel-heading">

                <div>
                  <h3>Telemetry Quality</h3>
                  <p>Prometheus collection validation</p>
                </div>

                <CheckCircle2
                  size={19}
                  className="success-icon"
                />

              </div>

              {!analysis && (
                <p>
                  Run AI Analysis to retrieve telemetry quality information.
                </p>
              )}

              {analysis && (
                <>

                  <div className="quality-score">

                    <strong>
                      {telemetryQuality?.scrape_coverage_ratio != null
                        ? `${(
                            telemetryQuality.scrape_coverage_ratio * 100
                          ).toFixed(1)}%`
                        : 'N/A'}
                    </strong>

                    <span>Scrape coverage</span>

                  </div>

                  <div className="quality-list">

                    <div>
                      <span>Telemetry complete</span>

                      <strong>
                        {telemetryQuality?.complete == null
                          ? 'Unknown'
                          : telemetryQuality.complete
                            ? 'Yes'
                            : 'No'}
                      </strong>
                    </div>

                    <div>
                      <span>Missing metrics</span>

                      <strong>
                        {telemetryQuality?.missing_metrics?.length ?? 'Unknown'}
                      </strong>
                    </div>

                    <div>
                      <span>Prometheus targets up</span>

                      <strong>
                        {telemetryQuality?.target_up_by_service &&
                        Object.keys(telemetryQuality.target_up_by_service).length > 0
                          ? `${Object.values(
                              telemetryQuality.target_up_by_service
                            ).filter(value => Number(value) === 1).length} / ${
                              Object.keys(
                                telemetryQuality.target_up_by_service
                              ).length
                            }`
                          : 'Unknown'}
                      </strong>
                    </div>

                    <div>
                      <span>API health</span>

                      <strong
                        className={
                          apiStatus === 'online'
                            ? 'success-text'
                            : 'muted-text'
                        }
                      >
                        {apiStatus === 'online'
                          ? 'Connected'
                          : apiStatus === 'offline'
                            ? 'Offline'
                            : 'Checking'}
                      </strong>
                    </div>

                  </div>

                </>
              )}

            </div>

          </div>

          {/* SERVICE DEPENDENCIES */}

          <div className="section-heading chart-heading">

            <div>
              <h3>Service Dependencies</h3>
              <p>Downstream request relationships</p>
            </div>

            <span className="small-tag">ARCHITECTURE</span>

          </div>

          <div className="panel dependency-panel">

            <div className="dependency-node order-node">

              <div className="node-icon">
                <Server size={19} />
              </div>

              <strong>Order</strong>
              <span>Port 8001</span>

              <small>
                <CheckCircle2 size={12} /> Healthy
              </small>

            </div>

            <div className="dependency-branches">

              <div className="branch">
                <span>REST API</span>
                <i />
              </div>

              <div className="branch">
                <span>REST API</span>
                <i />
              </div>

            </div>

            <div className="dependency-children">

              <div className="dependency-node child-node warning-node">

                <div className="node-icon">
                  <Zap size={18} />
                </div>

                <strong>Payment</strong>
                <span>Port 8002</span>

                <small>
                  <AlertTriangle size={12} /> High latency
                </small>

              </div>

              <div className="dependency-node child-node">

                <div className="node-icon">
                  <Server size={18} />
                </div>

                <strong>Inventory</strong>
                <span>Port 8003</span>

                <small>
                  <CheckCircle2 size={12} /> Healthy
                </small>

              </div>

            </div>

          </div>

          {/* FOOTER */}

          <footer>

            <span>
              MicroserviceRCA <b>·</b> AI-powered failure detection
            </span>

            <span>
              Backend API: {
                apiStatus === 'online'
                  ? 'Connected'
                  : apiStatus === 'offline'
                    ? 'Offline'
                    : 'Checking'
              }
            </span>

          </footer>

        </section>

      </main>

    </div>
  )
}

export default App
