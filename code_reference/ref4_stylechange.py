def factorial(num):
    f = 1
    i = 1
    while i <= num:
        f = f * i
        i += 1
    return f


def main():
    value = int(input("Enter a positive integer: "))
    result = factorial(value)
    print("Factorial is", result)


if __name__ == "__main__":
    main()
