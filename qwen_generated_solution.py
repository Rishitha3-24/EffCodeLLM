n, m = list(map(int, input().split()))
A = []
for _ in range(n):
    A.append(list(map(int, input().split())))

ans = 0
for i in range(n - 1):
    for j in range(m - 1):
        if A[i][j] != A[i][j + 1] or A[i + 1][j] != A[i + 1][j + 1]:
            ans += 1

if ans == 0:
    print(0)
elif ans == 2:
    print(1)
    print(1, 1)
    print(2, 2)
else:
    print(-1)
