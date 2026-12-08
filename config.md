# LayeredAoI 설정 (v1, 2026-11-09 사용자 확인)

코드는 각 표의 `키 | 값` 열을 읽는다. 근거는 `librarian/standards_numbers.md`.

## 계층 (layer)
| 키 | 값 | 설명 |
|---|---|---|
| layer.T4.period_s | 0.1 | 고동적(주변 객체, 협력 인지 융합). TS 22.186 10 msg/s |
| layer.T4.size_B | 6000 | TS 22.186 R.5.3-004 페이로드 |
| layer.T4.a_max_s | 0.15 | 발행 주기 + 지연을 넘는 최소 한도. 근거: TS 22.186 100 ms, Zhang 2022 ≤100 ms(차이는 확인 필요) |
| layer.T3.period_s | 1.0 | 과도 동적(신호 현시, 위험, 공사). Zhang 2022 거시 정보 AoI ≤1 s 규모 |
| layer.T3.size_B | 2000 | 가정(민감도 대상) |
| layer.T3.a_max_s | 3.0 | 1 s(Zhang 2022)와 30 s(TR 102 863 RHW) 사이 |
| layer.T2.period_s | 600 | 과도 정적(새 표지, 속도 제한 변경). Chen 2023 "수 시간" 변화, 발행은 지수 분포 평균값 |
| layer.T2.size_B | 20000 | 가정 |
| layer.T2.a_max_s | 1800 | 가정 |
| layer.T1.period_s | 0 | 0이면 시뮬레이션 중 갱신 없음(영구 정적 지도 타일) |
| layer.T1.size_B | 2000000 | 구역 HD map 타일, 가정(민감도 대상) |
| layer.T1.a_max_s | inf | 신선도 제약 없음, 첫 수신 지연만 의미 |
| layer.publish | periodic_jitter | periodic_jitter(주기 ±10%) 또는 poisson. T2는 항상 poisson |

## 망
| 키 | 값 | 설명 |
|---|---|---|
| rsu.radius_m | 300 | ReSwipe와 같음 |
| backhaul.delay_s | 0.010 | 단방향, RSU-MEC. 3GPP TS 23.501 표 5.7.4-1 NOTE 7(UPF가 접속망 가까이, 약 10 ms). LP1-06 (가) 11-20. 이전 0.0132 |
| radio.rate_bps | 50e6 | TS 22.186 R.5.3-005 |
| radio.proc_s | 0.005 | 가정 |
| ctrl.size_B | 100 | 구독, 해제, pull 요청, 경로 보고 크기 가정 |

## 실험
| 키 | 값 | 설명 |
|---|---|---|
| eps_sweep | 0.001,0.005,0.01,0.02,0.05,0.1 | 고정 목표가 아니라 운용점 훑기(사용자 결정). 조절 변수가 있는 방안(제안 방안 분위수, StatBound c_a, ReA 계층 한도 배율, RSUC 주기 배율)은 값마다 실행해 백홀 트래픽 대 위반율 곡선을 그린다. 조절 변수가 없는 방안(PullOnly, EarlySub, Oracle)은 점 하나 |
| envs | all | 98환경(밀도 14 × 제한속도 7) 전체, 사용자 결정. rep14 = 밀도 14단계 × 50 km/h |
| seeds.fit | 1-5 | 예측 오차 분포 추정용 |
| seeds.eval | 11-15 | 평가용 |
| warmup_s | 300 | 기록 시작 뒤 지표 집계 전 예열 |
| sim_s | 1800 | 기록 전체 |
| workers | 2 | ReSwipe 실행 중 상한 |

## 코더 추가 (2026-11-09 coder, 사용자 승인 2026-11-09)
위 표에 없어 구현에 필요했던 값이다. 근거가 없는 가정이며 `etc/logs/build_report_20261109.md`의 질의에 적었다. 이전 판은 `backup/config_20261109_before_coder_keys.md`.
| 키 | 값 | 설명 |
|---|---|---|
| mobility.root | path/to/mobility |  이동성 원본(읽기 전용) |
| layer.jitter_frac | 0.1 | periodic_jitter의 ±비율(위 layer.publish 설명의 ±10%) |
| layer.T2.publish | poisson | 위 layer.publish 설명의 "T2는 항상 poisson" |
| layer.T4.publish | cam | LP1-07: 구간 차량의 CAM 생성 규칙(EN 302 637-2, 4 m, 0.5 m/s, 0.1~1 s)으로 발행. period_s 0.1은 최소 간격 |
| predictor.speed_window_s | 60 | 최근 평균 속도 창(s) |
| predictor.min_hist_s | 10 | 속도 이력이 이보다 짧으면 fit seed 대체 속도 사용 |
| predictor.v_floor_mps | 0.5 | 예측 속도 하한(정체 시 0 나눗셈 방지) |
| predictor.hop_buckets | 4 | 오차 분포를 남은 RSU 수 1, 2, 3, 4 이상으로 나눔 |
| proposed.window_s | 60 | C3 예측 도착률 λ(t)의 시간 창(s) |
| proposed.lambda_prior_weight | 0.5 | 쓰지 않음(v5): 2026-11-11 사용자 결정으로 λ̂ = λ_보고 + Λ_fit·P(아직 보고 전)으로 바꿈(c3_boundary v3 Q4). 읽기만 하고 판정에 쓰지 않는다 |
| calib.seeds | 1-5 | 비교 방안 조절 변수 역산에 쓰는 fit seed(seeds.fit의 부분집합) |
| calib.statbound_ca | 1e1,1e2,1e3,1e4,1e5,1e6,1e7,1e8,1e9,1e10 | StatBound c_a 탐색 격자(바이트 단위 비용) |
| calib.rea_mult | 0.03,0.1,0.3,1,3,10,30 | ReA Â = 배율 × A_max^ℓ 탐색 격자 |
| calib.rsuc_mult | 0.1,0.2,0.5,1,2,5,10 | RSUC 주기 = 배율 × T_ℓ 탐색 격자 |

## 수요와 지표 정의 (2026-11-09 사용자 결정 Q1~Q7)
| 키 | 값 | 설명 |
|---|---|---|
| topic.unit | edge_dir | 토픽 = (교차로 사이 도로 한 방향 구간, 계층). 차량은 구역 안에서 자기 경로에 있는 구간 토픽만 필요. EN 302 895 구독의 영역 조건에 대응. zone = 구역 전체(이전 방식, 비교용) |
| viol.def | aos | 보유 판 AoI > A_max이고 더 새 판이 이미 생성된 경우만 위반(Age of Synchronization 계열). aoi = 이전 정의 |
| pull.refresh | on_expiry | pull 계열은 보유 판이 한도에 닿으면 구역 안에서 다시 요청. once = 진입 때 1회 |
| leave.detect_s | 1.0 | RSU가 차량 이탈을 아는 지연(비콘 시간 초과) |

## 경계와 pull 세부 (2026-11-09 사용자 결정, design/c3_boundary.md)
| 키 | 값 | 설명 |
|---|---|---|
| amax_ratio_sweep | 1.2,1.5,2,3,5 | 민감도: T3, T4 한도 = 비율 × 발행 주기. 계층별 push/pull 선택이 바뀌는 지점을 보인다. 기본 실험은 위 계층 표 값 |
| pull.lead | rtt_radio | 만료 직전(백홀 왕복 + 처리 + 무선 전송 시간만큼 먼저) 요청해 위반 제거(사용자 결정 2026-11-09) |
| prefetch.rule | if_error_lt_valid | 도착 전 미리 받기는 예측 오차 폭이 유효 시간보다 작을 때만 1회 |
| eps.meaning | first_receive_late | ε = 첫 수신이 늦을 확률. 전체 위반율은 결과로 보고 |
| T2.pull_hold | until_new | T2 pull은 새 판이 생길 때까지 서버에 걸어 둠 |
| stats.from_fit | true | 평균 체류, 앞당김 등 식의 입력은 fit seed에서 토픽별로 추정 |
| end.rule | detect | 구독 종료 = 실제 이탈 + leave.detect_s |

## v3 이후 수정 (2026-11-11 사용자 결정, build_report v3-5)
| 키 | 값 | 설명 |
|---|---|---|
| demand.until | edge_exit | 차량은 구역 진입부터 경로상 각 구간을 벗어날 때까지만 그 구간 토픽이 필요(사용자 결정). zone_exit = 이전 방식 |
| late.basis | a_max | 첫 수신 늦음 = 진입 순간 AoI ≤ A_max인 판을 받지 못함(사용자 결정, critic v2 N-1) |
| prefetch.valid | worst_or_quantile | 주기 발행 계층은 T(1+j), 포아송 발행 계층(T2)은 판 나이의 (1−ε) 분위수(사용자 결정, critic v2 N-2) |
| phase.axes | amax_ratio,sigma_over_H | 상 그림 축 = (한도/주기, 예측 오차/점유 길이), ε별 여러 장(사용자 결정, critic v2 N-3) |
| sweep.envs | all | 민감도 실행도 98환경 전체(사용자 결정, 약 250시간 예상) |
